"""Train and evaluate both CIS 5300 Milestone 3 Extension 1 models.

Place this script beside review_data.py in milestone3/. It reads ../data/
relative to the script and writes milestone3/outputs/seed42/ by default.

Install PyTorch for your device and install the other dependencies with:
    python -m pip install "transformers==4.51.3" scikit-learn

Run from the project root:
    python milestone3/train_extension1.py
    python milestone3/train_extension1.py --predict-only
    python milestone3/train_extension1.py --smoke-test-only --device cpu
"""

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import crc32

import numpy as np
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaModel,
    get_linear_schedule_with_warmup,
)

from review_data import (
    AUXILIARY_SPLIT,
    METADATA_FIELDS,
    SOURCE_SPLIT,
    TEST_SPLITS,
    ReviewSplit,
    load_auxiliary_train,
    load_source_data,
    load_test_split,
)


MILESTONE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MILESTONE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
SETTINGS = {
    "model_name": "FacebookAI/roberta-base",
    "model_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "seed": 42,
    "epochs": 3,
    "batch_size": 8,
    "eval_batch_size": 32,
    "max_length": 256,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_fraction": 0.10,
    "grl_lambda": 0.10,
    "positive_threshold": 0.5,
}
MODES = {"roberta_metadata": False, "roberta_metadata_dann": True}
DEFAULT_OUTPUT_DIR = MILESTONE_DIR / "outputs" / f"seed{SETTINGS['seed']}"


@dataclass
class Experiment:
    output_dir: Path
    device: torch.device
    tokenizer: PreTrainedTokenizerFast
    source_train: ReviewSplit
    source_dev: ReviewSplit
    aux_train: ReviewSplit
    metadata_scaler: StandardScaler
    manifest: dict

    @property
    def use_amp(self):
        return self.device.type == "cuda"


def prepare_experiment(output_dir, device):
    required_files = (
        MILESTONE_DIR / "review_data.py",
        DATA_DIR / SOURCE_SPLIT / "train.jsonl",
        DATA_DIR / SOURCE_SPLIT / "dev.jsonl",
        DATA_DIR / AUXILIARY_SPLIT / "train.jsonl",
        *(DATA_DIR / name / "test.jsonl" for name in TEST_SPLITS),
    )
    data_version = {}
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing project input: {path}")
        data_version[path.relative_to(PROJECT_ROOT).as_posix()] = f"{crc32(path.read_bytes()):08x}"

    source_train, source_dev, metadata_scaler = load_source_data(DATA_DIR)
    aux_train = load_auxiliary_train(DATA_DIR, metadata_scaler)
    if (len(source_train), len(source_dev), len(aux_train)) != (24000, 3000, 24000):
        raise ValueError("Source train/dev or auxiliary row counts differ from the M3 handoff.")
    assert source_train.labels is not None and set(source_train.domain_labels) == {0}
    assert aux_train.labels is None and set(aux_train.domain_labels) == {1}

    tokenizer = AutoTokenizer.from_pretrained(
        SETTINGS["model_name"], revision=SETTINGS["model_revision"], use_fast=True
    )
    manifest = {
        "settings": SETTINGS.copy(),
        "data_crc32": data_version,
        "metadata_fields": list(METADATA_FIELDS),
        "metadata_mean": metadata_scaler.mean_.tolist(),
        "metadata_scale": metadata_scaler.scale_.tolist(),
        "precision": "fp16 AMP" if device.type == "cuda" else "float32",
        "selection_metric": "source_dev_accuracy",
    }
    print(
        f"Source train = {len(source_train):,} | dev = {len(source_dev):,} "
        f"| auxiliary = {len(aux_train):,}"
    )
    return Experiment(
        output_dir=output_dir,
        device=device,
        tokenizer=tokenizer,
        source_train=source_train,
        source_dev=source_dev,
        aux_train=aux_train,
        metadata_scaler=metadata_scaler,
        manifest=manifest,
    )


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, coefficient):
        ctx.coefficient = coefficient
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


class ReviewModel(nn.Module):
    def __init__(self, encoder, use_dann):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        dropout = encoder.config.hidden_dropout_prob
        self.helpfulness_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width + len(METADATA_FIELDS), width),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(width, 2),
        )
        self.domain_head = nn.Linear(width, 2) if use_dann else None

    def encode(self, batch):
        states = self.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        return states[:, 0]

    def predict_helpfulness(self, text_features, metadata):
        combined = torch.cat((text_features, metadata.to(text_features.dtype)), dim=-1)
        return self.helpfulness_head(combined)

    def predict_domain(self, text_features, coefficient):
        return self.domain_head(GradientReversal.apply(text_features, coefficient))


def build_pretrained_model(use_dann, device):
    encoder = RobertaModel.from_pretrained(
        SETTINGS["model_name"],
        revision=SETTINGS["model_revision"],
        add_pooling_layer=False,
        use_safetensors=True,
    )
    return ReviewModel(encoder, use_dann).to(device)


def make_loader(run, split, batch_size, *, shuffle_seed=None, limit=None):
    max_length = SETTINGS["max_length"]
    size = len(split) if limit is None else min(len(split), limit)

    def collate(indices):
        batch = dict(run.tokenizer(
            [split.texts[i] for i in indices],
            truncation=True,
            max_length=max_length,
            padding=True,
            pad_to_multiple_of=8 if run.use_amp and max_length % 8 == 0 else None,
            return_tensors="pt",
        ))
        batch["metadata"] = torch.from_numpy(split.metadata[indices])
        if split.labels is not None:
            batch["labels"] = torch.from_numpy(split.labels[indices])
        if split.domain_labels is not None:
            batch["domain_labels"] = torch.from_numpy(split.domain_labels[indices])
        return batch

    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        range(size), batch_size=batch_size, shuffle=generator is not None,
        generator=generator, collate_fn=collate, pin_memory=run.use_amp,
    )


def to_device(run, batch):
    return {
        name: value.to(run.device, non_blocking=run.use_amp)
        for name, value in batch.items()
    }


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_losses(model, source, auxiliary=None):
    source_features = model.encode(source)
    helpfulness_logits = model.predict_helpfulness(source_features, source["metadata"])
    helpfulness_loss = F.cross_entropy(helpfulness_logits, source["labels"])

    domain_loss = None
    if auxiliary is not None:
        features = torch.cat((source_features, model.encode(auxiliary)), dim=0)
        domains = torch.cat((source["domain_labels"], auxiliary["domain_labels"]))
        domain_logits = model.predict_domain(features, SETTINGS["grl_lambda"])
        domain_loss = F.cross_entropy(domain_logits, domains)
    return helpfulness_loss, domain_loss


@torch.inference_mode()
def helpfulness_scores(run, model, loader):
    model.eval()
    all_scores = []
    for batch in loader:
        batch = to_device(run, batch)
        with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.use_amp):
            logits = model.predict_helpfulness(model.encode(batch), batch["metadata"])
        all_scores.append(logits.float().softmax(dim=-1)[:, 1].cpu().numpy())
    scores = np.concatenate(all_scores)
    if not np.isfinite(scores).all():
        raise FloatingPointError("The model produced a non-finite helpfulness score.")
    return scores


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_experiment(run, saved, *, for_prediction=False):
    current = run.manifest
    if for_prediction:
        # A CUDA-trained checkpoint can also be loaded for CPU inference.
        current = {**current, "precision": saved["precision"]}
    if saved != current:
        raise ValueError("Saved data or settings differ. Use the original inputs or a new --output-dir.")


def read_summary(run, mode, path, *, for_prediction=False):
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["mode"] != mode or summary["use_dann"] != MODES[mode]:
        raise ValueError(f"Training summary at {path} belongs to another model.")
    check_experiment(run, summary["experiment"], for_prediction=for_prediction)
    return summary


def train_arm(run, mode):
    use_dann = MODES[mode]
    run_dir = run.output_dir / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    summary_path = run_dir / "training.json"
    if summary_path.is_file() and best_path.is_file():
        previous = read_summary(run, mode, summary_path)
        print(f"{mode}: reusing the completed epoch {previous['best_epoch']} checkpoint.")
        return
    if best_path.is_file():
        previous_best = torch.load(best_path, map_location="cpu", weights_only=True)
        check_experiment(run, previous_best["experiment"])
        if previous_best["mode"] != mode:
            raise ValueError(f"Checkpoint at {best_path} belongs to another model.")
        del previous_best
        print(f"{mode}: restarting the incomplete training run.")

    seed = SETTINGS["seed"]
    seed_run(seed)
    model = build_pretrained_model(use_dann, run.device)
    batch_size = SETTINGS["batch_size"]
    source_loader = make_loader(run, run.source_train, batch_size, shuffle_seed=seed)
    dev_loader = make_loader(run, run.source_dev, SETTINGS["eval_batch_size"])
    aux_loader = make_loader(run, run.aux_train, batch_size, shuffle_seed=seed + 1) if use_dann else None

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
    )
    total_steps = len(source_loader) * SETTINGS["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(SETTINGS["warmup_fraction"] * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler(run.device.type, enabled=run.use_amp)
    best_accuracy = -1.0
    best_epoch = None
    history = []

    for epoch in range(1, SETTINGS["epochs"] + 1):
        started_at = time.monotonic()
        model.train()
        helpfulness_total = domain_total = 0.0
        skipped_steps = 0
        auxiliary_batches = iter(aux_loader) if use_dann else None
        progress = tqdm(source_loader, desc=f"{mode} · epoch {epoch}/{SETTINGS['epochs']}")

        for source_batch in progress:
            source_batch = to_device(run, source_batch)
            aux_batch = to_device(run, next(auxiliary_batches)) if use_dann else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.use_amp):
                help_loss, domain_loss = compute_losses(model, source_batch, aux_batch)
                loss = help_loss + domain_loss if use_dann else help_loss

            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            else:
                skipped_steps += 1

            helpfulness_total += help_loss.detach().item()
            if use_dann:
                domain_total += domain_loss.detach().item()

        scores = helpfulness_scores(run, model, dev_loader)
        predictions = scores >= SETTINGS["positive_threshold"]
        labels = run.source_dev.labels
        metrics = {
            "epoch": epoch,
            "train_helpfulness_loss": helpfulness_total / len(source_loader),
            "train_domain_loss": domain_total / len(source_loader) if use_dann else None,
            "dev_accuracy": float(accuracy_score(labels, predictions)),
            "dev_macro_f1": float(f1_score(labels, predictions, average="macro")),
            "dev_roc_auc": float(roc_auc_score(labels, scores)),
            "skipped_optimizer_steps": skipped_steps,
            "seconds": round(time.monotonic() - started_at, 1),
        }
        history.append(metrics)
        print(metrics)

        if metrics["dev_accuracy"] > best_accuracy:
            best_accuracy = metrics["dev_accuracy"]
            best_epoch = epoch
            temporary = best_path.with_suffix(".tmp")
            torch.save({
                "state_dict": model.state_dict(),
                "encoder_config": model.encoder.config.to_dict(),
                "experiment": run.manifest,
                "mode": mode,
                "epoch": epoch,
            }, temporary)
            temporary.replace(best_path)

    write_json(summary_path, {
        "mode": mode,
        "use_dann": use_dann,
        "experiment": run.manifest,
        "source_updates_per_epoch": len(source_loader),
        "best_epoch": best_epoch,
        "epochs": history,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "gpu": torch.cuda.get_device_name(run.device) if run.use_amp else None,
        },
    })
    print(f"{mode}: best epoch = {best_epoch}, dev accuracy = {best_accuracy:.4f}")


def smoke_test(run, use_dann):
    seed_run(SETTINGS["seed"])
    model = build_pretrained_model(use_dann, run.device)
    batch_size = SETTINGS["batch_size"]
    source_loader = make_loader(run, run.source_train, batch_size, limit=batch_size)
    source = to_device(run, next(iter(source_loader)))
    auxiliary = None
    if use_dann:
        aux_loader = make_loader(run, run.aux_train, batch_size, limit=batch_size)
        auxiliary = to_device(run, next(iter(aux_loader)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"])
    embeddings = model.encoder.embeddings.word_embeddings.weight
    before = embeddings[:1].detach().clone()

    with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.use_amp):
        help_loss, domain_loss = compute_losses(model, source, auxiliary)
        loss = help_loss + domain_loss if use_dann else help_loss
    assert torch.isfinite(loss).item()
    scaler = torch.amp.GradScaler(run.device.type, init_scale=128, enabled=run.use_amp)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    encoder_gradient = embeddings.grad[0]
    assert torch.isfinite(encoder_gradient).all() and torch.any(encoder_gradient != 0)
    assert model.helpfulness_head[-1].weight.grad is not None
    if use_dann:
        assert model.domain_head.weight.grad is not None
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, embeddings[:1].detach()), "The RoBERTa encoder did not update."

    dev_loader = make_loader(run, run.source_dev, batch_size, limit=batch_size)
    scores = helpfulness_scores(run, model, dev_loader)
    assert len(scores) == min(batch_size, len(run.source_dev))
    print(f"{'DANN' if use_dann else 'Metadata'} smoke test OK | loss = {loss.item():.4f}")


def run_smoke_tests(run):
    feature = torch.tensor([1.0], requires_grad=True)
    coefficient = SETTINGS["grl_lambda"]
    GradientReversal.apply(feature, coefficient).sum().backward()
    torch.testing.assert_close(feature.grad, torch.tensor([-coefficient]))
    for use_dann in MODES.values():
        smoke_test(run, use_dann)
        if run.use_amp:
            torch.cuda.empty_cache()


def restore_best(run, mode):
    run_dir = run.output_dir / mode
    summary_path = run_dir / "training.json"
    best_path = run_dir / "best.pt"
    if not summary_path.is_file() or not best_path.is_file():
        raise FileNotFoundError(f"{mode}: missing training.json or best.pt under {run_dir}.")
    summary = read_summary(run, mode, summary_path, for_prediction=True)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    check_experiment(run, checkpoint["experiment"], for_prediction=True)
    if checkpoint["mode"] != mode or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError(f"{mode}: best.pt and training.json do not match.")
    encoder = RobertaModel(
        RobertaConfig.from_dict(checkpoint["encoder_config"]), add_pooling_layer=False
    )
    model = ReviewModel(encoder, MODES[mode])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(run.device)


def write_predictions(path, scores, review_ids):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row_id, (score, review_id) in enumerate(zip(scores, review_ids, strict=True)):
            record = {
                "row_id": row_id,
                "prediction": int(float(score) >= SETTINGS["positive_threshold"]),
                "score": round(float(score), 6),
                "id": review_id,
            }
            output.write(json.dumps(record) + "\n")
    temporary.replace(path)


def predict_arm(run, mode, output_dir):
    model = restore_best(run, mode)
    files = []
    for split_name in TEST_SPLITS:
        split = load_test_split(DATA_DIR, split_name, run.metadata_scaler)
        assert split.labels is None
        loader = make_loader(run, split, SETTINGS["eval_batch_size"])
        scores = helpfulness_scores(run, model, loader)
        path = output_dir / f"{mode}.{split_name}.jsonl"
        write_predictions(path, scores, split.review_ids)
        files.append(path)
        print(f"{path.name} · {len(scores):,} rows")
    return files


def export_predictions(run):
    output_dir = run.output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for mode in MODES:
        files.extend(predict_arm(run, mode, output_dir))
        if run.use_amp:
            torch.cuda.empty_cache()

    target = run.output_dir / "predictions_for_C.zip"
    temporary = target.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, arcname=path.name)
    temporary.replace(target)
    print(f"Packed {len(files)} prediction files: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Checkpoints, training logs, and predictions (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test-only", action="store_true", help="Verify both models on one batch.")
    modes.add_argument("--predict-only", action="store_true", help="Use the saved best checkpoints.")
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cpu" and not (args.smoke_test_only or args.predict_only):
            parser.error("CUDA is unavailable. Use --device cpu to start full training on CPU.")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")

    device = torch.device(device_name)
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")
    run = prepare_experiment(args.output_dir.resolve(), device)
    if not args.predict_only:
        run_smoke_tests(run)
        if args.smoke_test_only:
            return
        for mode in MODES:
            train_arm(run, mode)
            if run.use_amp:
                torch.cuda.empty_cache()
    export_predictions(run)


if __name__ == "__main__":
    main()

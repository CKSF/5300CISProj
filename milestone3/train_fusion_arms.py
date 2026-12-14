"""Train one CIS 5300 Milestone 3 Extension 1 arm: fully fine-tuned RoBERTa + metadata (+ DANN).

Install PyTorch for your device and the other dependencies with:
    python -m pip install "transformers==4.51.3" scikit-learn tqdm

Run from the project root (one arm per call; see milestone3/README.md):
    python milestone3/train_fusion_arms.py --features none            # text-only control
    python milestone3/train_fusion_arms.py --features base            # rating, verified, length
    python milestone3/train_fusion_arms.py --features exposure_clean  # + review images
    python milestone3/train_fusion_arms.py --features exposure        # + product snapshot fields
    python milestone3/train_fusion_arms.py --features base --dann     # + domain-adversarial head
    python milestone3/train_fusion_arms.py --features exposure --fusion wide  # + linear metadata path
    python milestone3/train_fusion_arms.py --features exposure --smoke-test-only --device cpu

Training saves `last.pt` after every epoch and resumes from it, so a Colab disconnect only
loses the current epoch. Predictions (source dev + 5 test splits) go to <output-dir>/predictions/.
"""

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

import numpy as np
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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
    DEFAULT_DATA_DIR,
    FEATURE_SETS,
    SOURCE_SPLIT,
    TEST_SPLITS,
    ReviewSplit,
    load_auxiliary_train,
    load_source_data,
    load_test_split,
)


MILESTONE_DIR = Path(__file__).resolve().parent
SETTINGS = {
    "model_name": "FacebookAI/roberta-base",
    "model_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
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
WIDE_HEAD_LR = 1e-3  # --fusion wide: learning rate of the heads (the encoder keeps SETTINGS["lr"])


@dataclass
class Experiment:
    mode: str
    features: str
    use_dann: bool
    fusion: str
    seed: int
    data_dir: Path
    output_dir: Path
    device: torch.device
    tokenizer: PreTrainedTokenizerFast
    source_train: ReviewSplit
    source_dev: ReviewSplit
    aux_train: ReviewSplit | None
    metadata_scaler: object
    manifest: dict

    @property
    def use_amp(self):
        return self.device.type == "cuda"

    @property
    def n_metadata(self):
        return len(FEATURE_SETS[self.features])


def mode_name(features, use_dann, fusion="concat"):
    return f"roberta_{features}" + ("_wide" if fusion == "wide" else "") + ("_dann" if use_dann else "")


def prepare_experiment(args, device):
    data_dir = args.data_dir.resolve()
    required_files = (
        MILESTONE_DIR / "review_data.py",
        data_dir / SOURCE_SPLIT / "train.jsonl",
        data_dir / SOURCE_SPLIT / "dev.jsonl",
        *((data_dir / AUXILIARY_SPLIT / "train.jsonl",) if args.dann else ()),
        *(data_dir / name / "test.jsonl" for name in TEST_SPLITS),
    )
    data_version = {}
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing project input: {path}")
        key = path.name if path.parent == MILESTONE_DIR else path.relative_to(data_dir).as_posix()
        data_version[key] = f"{crc32(path.read_bytes()):08x}"

    source_train, source_dev, scaler = load_source_data(data_dir, args.features)
    aux_train = load_auxiliary_train(data_dir, scaler, args.features) if args.dann else None
    if (len(source_train), len(source_dev)) != (24000, 3000):
        raise ValueError("Source train/dev row counts differ from the M3 handoff.")
    assert source_train.labels is not None and set(source_train.domain_labels) == {0}
    if aux_train is not None:
        assert aux_train.labels is None and set(aux_train.domain_labels) == {1}

    tokenizer = AutoTokenizer.from_pretrained(
        SETTINGS["model_name"], revision=SETTINGS["model_revision"], use_fast=True
    )
    if args.fusion == "wide" and args.features == "none":
        raise ValueError("--fusion wide needs metadata; use --features base/exposure_clean/exposure.")
    mode = mode_name(args.features, args.dann, args.fusion)
    manifest = {
        "mode": mode,
        "seed": args.seed,
        "settings": SETTINGS.copy(),
        "data_crc32": data_version,
        "metadata_fields": list(FEATURE_SETS[args.features]),
        "metadata_mean": np.asarray(scaler.mean_).tolist(),
        "metadata_scale": np.asarray(scaler.scale_).tolist(),
        "precision": "fp16 AMP" if device.type == "cuda" else "float32",
        "selection_metric": "source_dev_accuracy",
    }
    if args.fusion == "wide":  # only added for wide runs, so earlier concat checkpoints still match
        manifest.update(fusion="wide", head_lr=WIDE_HEAD_LR)
    print(f"{mode} · seed {args.seed} · metadata = {list(FEATURE_SETS[args.features])}")
    print(f"Source train = {len(source_train):,} | dev = {len(source_dev):,}"
          + (f" | auxiliary = {len(aux_train):,}" if aux_train is not None else ""))
    return Experiment(
        mode=mode, features=args.features, use_dann=args.dann, fusion=args.fusion, seed=args.seed,
        data_dir=data_dir, output_dir=args.output_dir.resolve(), device=device,
        tokenizer=tokenizer, source_train=source_train, source_dev=source_dev,
        aux_train=aux_train, metadata_scaler=scaler, manifest=manifest,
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
    """RoBERTa first-token state, concatenated with metadata, then a two-layer head.

    With n_metadata = 0 this is the same architecture without metadata (text-only control).
    With wide=True a linear metadata -> logit path is added to the head's output ("wide & deep"),
    so the model can always fall back on a logistic regression over the metadata.
    """

    def __init__(self, encoder, n_metadata, use_dann, wide=False):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        dropout = encoder.config.hidden_dropout_prob
        self.helpfulness_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width + n_metadata, width),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(width, 2),
        )
        self.domain_head = nn.Linear(width, 2) if use_dann else None
        self.metadata_logits = nn.Linear(n_metadata, 2) if wide else None

    def encode(self, batch):
        states = self.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        return states[:, 0]

    def predict_helpfulness(self, text_features, metadata):
        metadata = metadata.to(text_features.dtype)
        logits = self.helpfulness_head(torch.cat((text_features, metadata), dim=-1))
        if self.metadata_logits is not None:
            logits = logits + self.metadata_logits(metadata)
        return logits

    def predict_domain(self, text_features, coefficient):
        return self.domain_head(GradientReversal.apply(text_features, coefficient))


def build_pretrained_model(run):
    encoder = RobertaModel.from_pretrained(
        SETTINGS["model_name"],
        revision=SETTINGS["model_revision"],
        add_pooling_layer=False,
        use_safetensors=True,
    )
    return ReviewModel(encoder, run.n_metadata, run.use_dann, run.fusion == "wide").to(run.device)


def make_optimizer(run, model):
    """AdamW; with --fusion wide the randomly initialized heads get their own, larger learning rate."""
    if run.fusion != "wide":
        return torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder}
    heads = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    return torch.optim.AdamW(
        [{"params": encoder, "lr": SETTINGS["lr"]}, {"params": heads, "lr": WIDE_HEAD_LR}],
        weight_decay=SETTINGS["weight_decay"],
    )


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


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def check_experiment(run, saved, *, for_prediction=False):
    current = run.manifest
    if for_prediction:
        # A CUDA-trained checkpoint can also be loaded for CPU inference.
        current = {**current, "precision": saved["precision"]}
    if saved != current:
        raise ValueError("Saved data or settings differ. Use the original inputs or a new --output-dir.")


def runtime_info(run):
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "scikit_learn": sklearn.__version__,
        "gpu": torch.cuda.get_device_name(run.device) if run.use_amp else None,
    }


def train(run):
    run.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = run.output_dir / "best.pt"
    last_path = run.output_dir / "last.pt"
    summary_path = run.output_dir / "training.json"
    if summary_path.is_file() and best_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        check_experiment(run, previous["experiment"])
        print(f"{run.mode}: already trained (best epoch {previous['best_epoch']}); skipping training.")
        return

    seed_run(run.seed)
    model = build_pretrained_model(run)
    source_loader = make_loader(run, run.source_train, SETTINGS["batch_size"], shuffle_seed=run.seed)
    dev_loader = make_loader(run, run.source_dev, SETTINGS["eval_batch_size"])
    aux_loader = (make_loader(run, run.aux_train, SETTINGS["batch_size"], shuffle_seed=run.seed + 1)
                  if run.use_dann else None)

    optimizer = make_optimizer(run, model)
    total_steps = len(source_loader) * SETTINGS["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(SETTINGS["warmup_fraction"] * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler(run.device.type, enabled=run.use_amp)
    best_accuracy, best_epoch, history, start_epoch = -1.0, None, [], 1

    if last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        check_experiment(run, state["experiment"])
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        if run.use_amp and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        best_accuracy, best_epoch, history = state["best_accuracy"], state["best_epoch"], state["history"]
        start_epoch = state["epoch"] + 1
        # Replay the shuffles of finished epochs so the data order matches an uninterrupted run.
        for _ in range(state["epoch"]):
            list(source_loader.sampler)
            if aux_loader is not None:
                list(aux_loader.sampler)
        print(f"{run.mode}: resuming after epoch {state['epoch']}.")
        del state

    for epoch in range(start_epoch, SETTINGS["epochs"] + 1):
        started_at = time.monotonic()
        model.train()
        helpfulness_total = domain_total = 0.0
        skipped_steps = 0
        auxiliary_batches = iter(aux_loader) if run.use_dann else None
        progress = tqdm(source_loader, desc=f"{run.mode} · epoch {epoch}/{SETTINGS['epochs']}",
                        mininterval=30)

        for source_batch in progress:
            source_batch = to_device(run, source_batch)
            aux_batch = to_device(run, next(auxiliary_batches)) if run.use_dann else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.use_amp):
                help_loss, domain_loss = compute_losses(model, source_batch, aux_batch)
                loss = help_loss + domain_loss if run.use_dann else help_loss

            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            else:
                skipped_steps += 1

            helpfulness_total += help_loss.detach().item()
            if run.use_dann:
                domain_total += domain_loss.detach().item()

        scores = helpfulness_scores(run, model, dev_loader)
        predictions = scores >= SETTINGS["positive_threshold"]
        labels = run.source_dev.labels
        metrics = {
            "epoch": epoch,
            "train_helpfulness_loss": helpfulness_total / len(source_loader),
            "train_domain_loss": domain_total / len(source_loader) if run.use_dann else None,
            "dev_accuracy": float(accuracy_score(labels, predictions)),
            "dev_macro_f1": float(f1_score(labels, predictions, average="macro")),
            "dev_roc_auc": float(roc_auc_score(labels, scores)),
            "skipped_optimizer_steps": skipped_steps,
            "seconds": round(time.monotonic() - started_at, 1),
        }
        history.append(metrics)
        print(metrics, flush=True)

        if metrics["dev_accuracy"] > best_accuracy:
            best_accuracy, best_epoch = metrics["dev_accuracy"], epoch
            atomic_save({
                "state_dict": model.state_dict(),
                "encoder_config": model.encoder.config.to_dict(),
                "experiment": run.manifest,
                "epoch": epoch,
            }, best_path)
        if epoch < SETTINGS["epochs"]:
            atomic_save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if run.use_amp else None,
                "experiment": run.manifest,
                "epoch": epoch,
                "best_accuracy": best_accuracy,
                "best_epoch": best_epoch,
                "history": history,
            }, last_path)

    write_json(summary_path, {
        "mode": run.mode,
        "experiment": run.manifest,
        "source_updates_per_epoch": len(source_loader),
        "best_epoch": best_epoch,
        "epochs": history,
        "runtime": runtime_info(run),
    })
    last_path.unlink(missing_ok=True)
    print(f"{run.mode}: best epoch = {best_epoch}, dev accuracy = {best_accuracy:.4f}")


def smoke_test(run):
    feature = torch.tensor([1.0], requires_grad=True)
    GradientReversal.apply(feature, SETTINGS["grl_lambda"]).sum().backward()
    torch.testing.assert_close(feature.grad, torch.tensor([-SETTINGS["grl_lambda"]]))

    seed_run(run.seed)
    model = build_pretrained_model(run)
    batch_size = SETTINGS["batch_size"]
    source = to_device(run, next(iter(make_loader(run, run.source_train, batch_size, limit=batch_size))))
    auxiliary = None
    if run.use_dann:
        auxiliary = to_device(run, next(iter(make_loader(run, run.aux_train, batch_size, limit=batch_size))))
    assert source["metadata"].shape == (batch_size, run.n_metadata)
    optimizer = make_optimizer(run, model)
    embeddings = model.encoder.embeddings.word_embeddings.weight
    before = embeddings[:1].detach().clone()

    with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.use_amp):
        help_loss, domain_loss = compute_losses(model, source, auxiliary)
        loss = help_loss + domain_loss if run.use_dann else help_loss
    assert torch.isfinite(loss).item()
    scaler = torch.amp.GradScaler(run.device.type, init_scale=128, enabled=run.use_amp)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    encoder_gradient = embeddings.grad[0]
    assert torch.isfinite(encoder_gradient).all() and torch.any(encoder_gradient != 0)
    assert model.helpfulness_head[-1].weight.grad is not None
    if run.n_metadata:
        metadata_weights = model.helpfulness_head[1].weight.grad[:, -run.n_metadata:]
        assert torch.any(metadata_weights != 0), "Metadata columns received no gradient."
    if run.use_dann:
        assert model.domain_head.weight.grad is not None
    if model.metadata_logits is not None:
        assert torch.any(model.metadata_logits.weight.grad != 0), "Wide metadata path received no gradient."
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, embeddings[:1].detach()), "The RoBERTa encoder did not update."

    scores = helpfulness_scores(run, model, make_loader(run, run.source_dev, batch_size, limit=batch_size))
    assert len(scores) == batch_size
    print(f"{run.mode} smoke test OK | loss = {loss.item():.4f} | metadata dims = {run.n_metadata}")
    del model, optimizer
    if run.use_amp:
        torch.cuda.empty_cache()


def restore_best(run):
    summary_path = run.output_dir / "training.json"
    best_path = run.output_dir / "best.pt"
    if not summary_path.is_file() or not best_path.is_file():
        raise FileNotFoundError(f"{run.mode}: missing training.json or best.pt under {run.output_dir}.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    check_experiment(run, summary["experiment"], for_prediction=True)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    check_experiment(run, checkpoint["experiment"], for_prediction=True)
    if checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError(f"{run.mode}: best.pt and training.json do not match.")
    encoder = RobertaModel(RobertaConfig.from_dict(checkpoint["encoder_config"]), add_pooling_layer=False)
    model = ReviewModel(encoder, run.n_metadata, run.use_dann, run.fusion == "wide")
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


def predict(run):
    model = restore_best(run)
    output_dir = run.output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = [("dev", run.source_dev)] + [
        (name, load_test_split(run.data_dir, name, run.metadata_scaler, run.features))
        for name in TEST_SPLITS
    ]
    for name, split in splits:
        scores = helpfulness_scores(run, model, make_loader(run, split, SETTINGS["eval_batch_size"]))
        path = output_dir / f"{run.mode}.{name}.jsonl"
        write_predictions(path, scores, split.review_ids)
        print(f"{path.name} · {len(scores):,} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", choices=tuple(FEATURE_SETS), default="exposure")
    parser.add_argument("--dann", action="store_true", help="Add the domain-adversarial head.")
    parser.add_argument("--fusion", choices=("concat", "wide"), default="concat",
                        help="concat: [h; m] -> head (M3 runs). wide: + linear m -> logit path, heads at lr 1e-3.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Checkpoints, logs, predictions (default: milestone3/outputs/<mode>/seed<seed>)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--smoke-test-only", action="store_true", help="Check one training step.")
    actions.add_argument("--predict-only", action="store_true", help="Use the saved best checkpoint.")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = MILESTONE_DIR / "outputs" / mode_name(args.features, args.dann, args.fusion) / f"seed{args.seed}"

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cpu" and not (args.smoke_test_only or args.predict_only):
            parser.error("CUDA is unavailable. Use --device cpu to start full training on CPU.")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")

    device = torch.device(device_name)
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}")
    run = prepare_experiment(args, device)
    if not args.predict_only:
        smoke_test(run)
        if args.smoke_test_only:
            return
        train(run)
    predict(run)


if __name__ == "__main__":
    main()

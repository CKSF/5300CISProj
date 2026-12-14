"""Run the CIS 5300 Extension 1 ablations on Robert's expanded data_m3/ build.

From the repository root, with data_m3/ beside milestone3/:
    python milestone3/train_extension1.py --stage search
    python milestone3/train_extension1.py --stage main
    python milestone3/train_extension1.py --stage main --mode text-only
    python milestone3/train_extension1.py --stage length

The default stage is all. Search uses source dev and one search seed; final
experiments use the three paired seeds in --seeds. Results default to
milestone3/CIS5300_M3_Extension1_Expanded/{runs,predictions}.
Install device-appropriate PyTorch and transformers==4.51.3, scikit-learn,
and tqdm.
"""

import argparse
import json
import math
import random
import re
import statistics
import tempfile
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import crc32

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, RobertaConfig, RobertaModel, get_linear_schedule_with_warmup


M3_DIR = Path(__file__).resolve().parent
# data/data_m3/ is the repository layout; data_m3/ at the root is the original handoff layout.
DEFAULT_DATA_DIR = next((p for p in (M3_DIR.parent / "data" / "data_m3", M3_DIR.parent / "data_m3") if p.is_dir()),
                        M3_DIR.parent / "data" / "data_m3")
DEFAULT_RESULTS_ROOT = M3_DIR / "CIS5300_M3_Extension1_Expanded"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_ROOT / "runs"
DEFAULT_PREDICTIONS_DIR = DEFAULT_RESULTS_ROOT / "predictions"
MODEL = "FacebookAI/roberta-base"
REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
SOURCE = "electronics_2015_2018"
TARGET_DOMAINS = (
    "shift_electronics_2021",
    "shift_books_2015_2018",
    "shift_home_kitchen_2015_2018",
    "shift_beauty_2015_2018",
)
TEST_SPLITS = (SOURCE, *TARGET_DOMAINS)
FEATURES = (
    "rating_1", "rating_2", "rating_3", "rating_4", "rating_5",
    "verified_purchase", "log_word_count", "digits_per_word",
    "title_word_count", "has_paragraphs", "images",
)
SNAPSHOT_FEATURES = ("log_rating_number", "rating_deviation")
PARAGRAPH_BREAK = re.compile(r"<br\s*/?>|[\r\n]", re.IGNORECASE)
LEARNING_RATES = (1e-5, 2e-5, 3e-5)
EPOCHS = (2, 3, 4)
BATCH_SIZES = (16, 32)
LAMBDAS = (0.05, 0.1, 0.3, 1.0)
BASE_SEEDS = (42, 43, 44)
META_WIDTH = 32
WEIGHT_DECAY = 0.01
LR_WARMUP = 0.1
EVAL_BATCH_SIZE = 32


@dataclass(frozen=True)
class Arm:
    name: str
    metadata: bool = False
    dann: bool = False
    max_length: int = 256
    truncation: str = "head"
    mask_word_count: bool = False


TEXT = Arm("roberta_text")
META = Arm("roberta_metadata", metadata=True)
DANN = Arm("roberta_metadata_dann", metadata=True, dann=True)
MAIN_ARMS = (TEXT, META, DANN)
MAIN_MODES = {"text-only": TEXT, "metadata": META, "dann": DANN}
LENGTH_ARMS = (
    Arm("roberta_text_512", max_length=512),
    Arm("roberta_metadata_512", metadata=True, max_length=512),
    Arm("roberta_text_head_tail", truncation="head_tail"),
    Arm("roberta_metadata_head_tail", metadata=True, truncation="head_tail"),
    Arm("roberta_metadata_no_length", metadata=True, mask_word_count=True),
)


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float
    epochs: int
    batch_size: int

    @property
    def directory_name(self):
        return f"lr-{self.learning_rate:g}_epochs-{self.epochs}_batch-{self.batch_size}"


@dataclass
class Reviews:
    ids: list[str]
    tokens: list[list[int]]
    token_counts: np.ndarray
    metadata: np.ndarray | None
    labels: np.ndarray | None

    def __len__(self):
        return len(self.ids)


@dataclass
class Experiment:
    args: argparse.Namespace
    device: torch.device
    tokenizer: object
    train: Reviews
    dev: Reviews
    auxiliary: Reviews
    scaler: StandardScaler
    features: tuple[str, ...]
    manifest: dict
    tests: dict

    @property
    def amp(self):
        return self.device.type == "cuda"


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def text_fields(row):
    return (row.get("title") or "").strip(), (row.get("text") or "").strip()


def feature_vector(row, include_snapshot):
    raw_rating = row["rating"]
    if type(raw_rating) not in (int, float) or raw_rating not in (1, 2, 3, 4, 5):
        raise ValueError(f"Invalid rating for {row['id']}")
    if not isinstance(row["verified_purchase"], bool):
        raise ValueError(f"Invalid verified_purchase for {row['id']}")
    rating = int(raw_rating)
    title, body = text_fields(row)
    full_text = f"{title} {body}"
    words = len(full_text.split())
    image = row.get("images")
    values = [float(rating == star) for star in range(1, 6)] + [
        float(row["verified_purchase"]), math.log1p(words),
        sum(char.isdecimal() for char in full_text) / max(words, 1),
        len(title.split()), float(bool(PARAGRAPH_BREAK.search(row.get("text") or ""))),
        float(image) if isinstance(image, bool) else np.nan,
    ]
    if include_snapshot:
        count, average = row.get("rating_number"), row.get("average_rating")
        valid_count = type(count) in (int, float) and math.isfinite(count) and count >= 0
        valid_average = type(average) in (int, float) and 1 <= average <= 5
        values.extend([
            math.log1p(count) if valid_count else np.nan,
            rating - average if valid_average else np.nan,
        ])
    return values


def raw_metadata(rows, include_snapshot):
    return np.asarray([feature_vector(row, include_snapshot) for row in rows], dtype=np.float64)


def scaled_metadata(raw, scaler):
    # Rating one-hot stays binary; missing optional values use the source mean.
    numeric = scaler.transform(raw[:, 5:])
    numeric = np.nan_to_num(numeric, nan=0.0)
    return np.column_stack((raw[:, :5], numeric)).astype(np.float32)


def tokenize(rows, tokenizer, metadata=None, *, labeled=False, auxiliary=False):
    if not rows:
        raise ValueError("Empty review split")
    texts = []
    for row in rows:
        title, body = text_fields(row)
        texts.append(f"{title} </s> {body}".strip() if title else body)
    tokens = []
    for start in range(0, len(texts), 512):
        chunk = tokenizer(
            texts[start:start + 512], add_special_tokens=False, truncation=False, verbose=False
        )
        tokens.extend(chunk["input_ids"])
    labels = None
    if labeled:
        if any(not isinstance(row.get("label"), bool) for row in rows):
            raise ValueError("Labeled splits must contain Boolean helpfulness labels")
        labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    ids = [str(i) for i in range(len(rows))] if auxiliary else [row["id"] for row in rows]
    special = tokenizer.num_special_tokens_to_add(pair=False)
    sizes = np.asarray([len(ids) + special for ids in tokens], dtype=np.int32)
    return Reviews(ids, tokens, sizes, metadata, labels)


def checksum(path):
    return f"{crc32(path.read_bytes()):08x}"


def prepare_experiment(args, device):
    source_dir = args.data_dir / SOURCE
    train_path, dev_path = source_dir / "train.jsonl", source_dir / "dev.jsonl"
    aux_paths = [args.data_dir / "dann_auxiliary" / f"{name}.jsonl" for name in TARGET_DOMAINS]
    for path in (train_path, dev_path, *aux_paths):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Extract Robert's data_m3.zip or pass --data-dir.")

    train_rows, dev_rows = read_rows(train_path), read_rows(dev_path)
    aux_rows = []
    aux_counts = {}
    for path in aux_paths:
        rows = read_rows(path)
        if not rows or any(set(row) - {"title", "text"} for row in rows):
            raise ValueError(f"Expected a nonempty text-only target-domain split in {path}")
        aux_counts[path.stem] = len(rows)
        aux_rows.extend(rows)

    feature_names = FEATURES + (SNAPSHOT_FEATURES if args.include_snapshot else ())
    train_raw = raw_metadata(train_rows, args.include_snapshot)
    absent = np.isnan(train_raw).all(axis=0)
    if absent.any():
        raise ValueError(f"No source-train values for {[name for name, missing in zip(feature_names, absent) if missing]}")
    scaler = StandardScaler().fit(train_raw[:, 5:])
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    train = tokenize(train_rows, tokenizer, scaled_metadata(train_raw, scaler), labeled=True)
    dev = tokenize(dev_rows, tokenizer, scaled_metadata(raw_metadata(dev_rows, args.include_snapshot), scaler), labeled=True)
    auxiliary = tokenize(aux_rows, tokenizer, auxiliary=True)
    manifest = {
        "protocol": "m3_matched_ablations_v1",
        "model": args.model,
        "revision": args.revision,
        "data_crc32": {str(p.relative_to(args.data_dir)): checksum(p) for p in (train_path, dev_path, *aux_paths)},
        "source_train_rows": len(train),
        "source_dev_rows": len(dev),
        "auxiliary_rows": aux_counts,
        "metadata_fields": list(feature_names),
        "metadata_projection_width": META_WIDTH,
        "metadata_mean": scaler.mean_.tolist(),
        "metadata_scale": scaler.scale_.tolist(),
        "precision": "fp16 AMP" if device.type == "cuda" else "float32",
        "weight_decay": WEIGHT_DECAY,
        "lr_warmup_fraction": LR_WARMUP,
    }
    print(f"Source train/dev {len(train):,}/{len(dev):,} | unlabeled target {len(auxiliary):,}")
    return Experiment(args, device, tokenizer, train, dev, auxiliary, scaler, feature_names, manifest, {})


def get_test(run, split):
    if split not in run.tests:
        rows = read_rows(run.args.data_dir / split / "test.jsonl")
        raw = raw_metadata(rows, run.args.include_snapshot)
        run.tests[split] = tokenize(rows, run.tokenizer, scaled_metadata(raw, run.scaler), labeled=True)
    return run.tests[split]


def truncate(ids, budget, policy):
    if len(ids) <= budget:
        return ids
    if policy == "head":
        return ids[:budget]
    head = (budget + 1) // 2
    return ids[:head] + ids[-(budget - head):] if budget > head else ids[:head]


def make_loader(run, split, arm, batch_size, *, seed=None):
    tok = run.tokenizer
    budget = arm.max_length - tok.num_special_tokens_to_add(pair=False)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def collate(indices):
        sequences = [
            tok.build_inputs_with_special_tokens(truncate(split.tokens[i], budget, arm.truncation))
            for i in indices
        ]
        width = max(map(len, sequences))
        if run.amp:
            width = min(arm.max_length, math.ceil(width / 8) * 8)
        ids = torch.full((len(indices), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(sequences):
            ids[i, :len(seq)] = torch.as_tensor(seq)
            mask[i, :len(seq)] = 1
        batch = {"input_ids": ids, "attention_mask": mask}
        if split.labels is not None:
            batch["labels"] = torch.from_numpy(split.labels[indices])
        if arm.metadata and split.metadata is not None:
            metadata = split.metadata[indices]
            if arm.mask_word_count:
                metadata[:, run.features.index("log_word_count")] = 0.0
            batch["metadata"] = torch.from_numpy(metadata)
        return batch

    return DataLoader(
        range(len(split)), batch_size=batch_size, shuffle=seed is not None,
        generator=generator, collate_fn=collate, pin_memory=run.amp,
    )


def move(run, batch):
    return {key: value.to(run.device, non_blocking=run.amp) for key, value in batch.items()}


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, coefficient):
        ctx.coefficient = coefficient
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


class ReviewModel(nn.Module):
    def __init__(self, encoder, metadata_fields, arm):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        dropout = encoder.config.hidden_dropout_prob
        self.metadata_projector = nn.Sequential(nn.Linear(metadata_fields, META_WIDTH), nn.Tanh())
        self.helpfulness_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width + META_WIDTH, width),
            nn.Tanh(), nn.Dropout(dropout), nn.Linear(width, 2),
        )
        self.domain_head = None
        if arm.dann:
            # Preserve the common arms' RNG state when adding the discriminator.
            with torch.random.fork_rng(devices=[]):
                self.domain_head = nn.Sequential(
                    nn.Linear(width, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 2)
                )

    def encode(self, batch):
        states = self.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        return states[:, 0]

    def helpfulness(self, text, metadata=None):
        projected = (
            self.metadata_projector(metadata).to(text.dtype) if metadata is not None
            else text.new_zeros((len(text), META_WIDTH))
        )
        return self.helpfulness_head(torch.cat((text, projected), dim=-1))

    def domain(self, text, coefficient):
        return self.domain_head(GradientReversal.apply(text, coefficient))


def new_model(run, arm):
    encoder = RobertaModel.from_pretrained(
        run.args.model, revision=run.args.revision, add_pooling_layer=False, use_safetensors=True
    )
    return ReviewModel(encoder, len(run.features), arm).to(run.device)


def grl_coefficient(peak, batch_index, steps_per_epoch):
    return peak * min(batch_index / max(steps_per_epoch - 1, 1), 1.0)


def domain_step(model, source_features, auxiliary, coefficient):
    target_features = model.encode(auxiliary)
    logits = model.domain(torch.cat((source_features, target_features), dim=0), coefficient)
    src, tgt = logits.split((len(source_features), len(target_features)))
    src_labels = torch.zeros(len(src), device=src.device, dtype=torch.long)
    tgt_labels = torch.ones(len(tgt), device=tgt.device, dtype=torch.long)
    loss = 0.5 * (F.cross_entropy(src, src_labels) + F.cross_entropy(tgt, tgt_labels))
    correct = torch.stack(((src.argmax(-1) == src_labels).sum(), (tgt.argmax(-1) == tgt_labels).sum()))
    return loss, correct


@torch.inference_mode()
def predict(run, model, loader):
    model.eval()
    margins = []
    for batch in loader:
        batch = move(run, batch)
        with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.amp):
            logits = model.helpfulness(model.encode(batch), batch.get("metadata"))
        logits = logits.float()
        margins.append((logits[:, 1] - logits[:, 0]).cpu())
    margins = torch.cat(margins)
    if not torch.isfinite(margins).all():
        raise FloatingPointError("Non-finite helpfulness logits")
    return margins.sigmoid().numpy(), margins.numpy()


def metrics(labels, scores):
    predicted = scores >= 0.5
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", labels=[0, 1], zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_predictions(path, split, arm, scores, margins, *, include_labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for index, (review_id, score, logit, token_count) in enumerate(
            zip(split.ids, scores, margins, split.token_counts, strict=True)
        ):
            row = {
                "row_id": index, "id": review_id, "prediction": int(score >= 0.5),
                "score": float(score), "logit": float(logit), "token_count": int(token_count),
                "truncated": bool(token_count > arm.max_length),
            }
            if include_labels:
                row["label"] = int(split.labels[index])
            output.write(json.dumps(row) + "\n")
    temporary.replace(path)


def training_signature(run, arm, hyperparameters, seed, peak):
    return {
        "experiment": run.manifest, "arm": asdict(arm), "hyperparameters": asdict(hyperparameters),
        "seed": seed, "grl_peak": peak, "grl_schedule": "linear_first_epoch" if arm.dann else None,
        "selection_metric": "source_dev_accuracy", "eval_every": "half_epoch",
    }


def train(run, arm, hp, seed, peak, *, retain_weights):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = new_model(run, arm)
    train_loader = make_loader(run, run.train, arm, hp.batch_size, seed=seed)
    dev_loader = make_loader(run, run.dev, arm, EVAL_BATCH_SIZE)
    aux_loader = make_loader(run, run.auxiliary, arm, hp.batch_size, seed=seed + 1) if arm.dann else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.learning_rate, weight_decay=WEIGHT_DECAY)
    batches_per_epoch = len(train_loader)
    total_steps = hp.epochs * batches_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, int(LR_WARMUP * total_steps), total_steps)
    scaler = torch.amp.GradScaler(run.device.type, enabled=run.amp)
    best_metrics, best_weights = None, None
    history = []
    aux_batches = iter(aux_loader) if arm.dann else None
    global_batch = 0

    for epoch in range(1, hp.epochs + 1):
        model.train()
        help_loss_sum = domain_loss_sum = 0.0
        domain_correct = torch.zeros(2, device=run.device)
        source_seen = target_seen = interval_batches = skipped = 0
        progress = tqdm(train_loader, desc=f"{arm.name} seed={seed} epoch={epoch}/{hp.epochs}")
        for batch_index, source in enumerate(progress, 1):
            source = move(run, source)
            auxiliary = None
            coefficient = grl_coefficient(peak, global_batch, batches_per_epoch) if arm.dann else 0.0
            if arm.dann:
                auxiliary = next(aux_batches, None)
                if auxiliary is None:
                    aux_batches = iter(aux_loader)
                    auxiliary = next(aux_batches)
                auxiliary = move(run, auxiliary)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(run.device.type, dtype=torch.float16, enabled=run.amp):
                text = model.encode(source)
                help_logits = model.helpfulness(text, source.get("metadata"))
                help_loss = F.cross_entropy(help_logits, source["labels"])
                loss = help_loss
                if arm.dann:
                    domain_loss, correct = domain_step(model, text, auxiliary, coefficient)
                    loss = loss + domain_loss
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            else:
                skipped += 1

            global_batch += 1
            interval_batches += 1
            help_loss_sum += help_loss.detach().item()
            if arm.dann:
                domain_loss_sum += domain_loss.detach().item()
                domain_correct += correct
                source_seen += len(text)
                target_seen += len(auxiliary["input_ids"])

            if batch_index not in ((batches_per_epoch + 1) // 2, batches_per_epoch):
                continue
            scores, _ = predict(run, model, dev_loader)
            dev_metrics = metrics(run.dev.labels, scores)
            src_accuracy, tgt_accuracy, domain_accuracy = None, None, None
            if arm.dann:
                hits = domain_correct.cpu().tolist()
                src_accuracy, tgt_accuracy = hits[0] / source_seen, hits[1] / target_seen
                domain_accuracy = 0.5 * (src_accuracy + tgt_accuracy)
            event = {
                "epoch": epoch - 1 + batch_index / batches_per_epoch,
                "batch": global_batch, "source_dev": dev_metrics,
                "train_helpfulness_loss": help_loss_sum / interval_batches,
                "train_domain_loss": domain_loss_sum / interval_batches if arm.dann else None,
                "train_domain_accuracy": domain_accuracy,
                "train_domain_source_accuracy": src_accuracy,
                "train_domain_target_accuracy": tgt_accuracy,
                "grl_coefficient": coefficient if arm.dann else None,
                "skipped_optimizer_steps": skipped,
            }
            history.append(event)
            print(json.dumps(event), flush=True)
            if best_metrics is None or dev_metrics["accuracy"] > best_metrics["source_dev"]["accuracy"]:
                best_metrics = event
                if retain_weights:
                    best_weights = {name: value.detach().to(device="cpu", copy=True)
                                    for name, value in model.state_dict().items()}
            model.train()
            help_loss_sum = domain_loss_sum = 0.0
            domain_correct.zero_()
            source_seen = target_seen = interval_batches = skipped = 0
    if retain_weights:
        model.load_state_dict(best_weights)
    return model, {"best": best_metrics, "evaluations": history}


def search_trial(run, directory, arm, hp, seed, peak=0.0):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "training.json"
    signature = training_signature(run, arm, hp, seed, peak)
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["configuration"] != signature:
            raise ValueError(f"Different settings already use {directory}; choose another --output-dir.")
        return saved
    model, summary = train(run, arm, hp, seed, peak, retain_weights=False)
    del model
    if run.amp:
        torch.cuda.empty_cache()
    result = {"configuration": signature, **summary}
    write_json(path, result)
    return result


def best_accuracy(row):
    return row["best"]["source_dev"]["accuracy"]


def run_search(run):
    output = run.args.output_dir
    seed = run.args.search_seed
    optimizer_records = []
    for values in product(LEARNING_RATES, EPOCHS, BATCH_SIZES):
        hp = Hyperparameters(*values)
        directory = output / "search" / "optimizer" / hp.directory_name
        optimizer_records.append(search_trial(run, directory, TEXT, hp, seed))
    winner = max(optimizer_records, key=best_accuracy)
    hp = Hyperparameters(**winner["configuration"]["hyperparameters"])

    dann_records = [
        search_trial(run, output / "search" / "dann" / f"lambda-{peak:g}", DANN, hp, seed, peak)
        for peak in LAMBDAS
    ]
    winner_dann = max(dann_records, key=best_accuracy)
    selection = {
        "experiment": run.manifest,
        "search_seed": seed,
        "selection_metric": "source_dev_accuracy",
        "hyperparameters": asdict(hp),
        "grl_peak": winner_dann["configuration"]["grl_peak"],
        "optimizer_trials": [
            {**row["configuration"]["hyperparameters"], "best": row["best"]} for row in optimizer_records
        ],
        "lambda_trials": [
            {"grl_peak": row["configuration"]["grl_peak"], "best": row["best"]} for row in dann_records
        ],
    }
    write_json(output / "selection.json", selection)
    print(f"Selected {asdict(hp)}; GRL peak {selection['grl_peak']}")
    return selection


def prediction_files(run, arm, seed):
    return {split: run.args.predictions_dir / f"{arm.name}.seed{seed}.{split}.jsonl"
            for split in ("dev", *TEST_SPLITS)}


def export_model(run, model, arm, paths):
    for split_name, path in paths.items():
        split = run.dev if split_name == "dev" else get_test(run, split_name)
        scores, margins = predict(run, model, make_loader(run, split, arm, EVAL_BATCH_SIZE))
        write_predictions(path, split, arm, scores, margins, include_labels=split_name == "dev")


def matched_run(run, arm, hp, seed, peak):
    directory = run.args.output_dir / "final" / f"{arm.name}.seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    summary_path, checkpoint_path = directory / "training.json", directory / "best.pt"
    signature = training_signature(run, arm, hp, seed, peak)
    paths = prediction_files(run, arm, seed)
    saved = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    if saved is not None and saved["configuration"] != signature:
        raise ValueError(f"Different settings already use {directory}; choose another --output-dir.")
    needs_checkpoint = run.args.save_checkpoints and not checkpoint_path.is_file()
    if saved is not None and all(path.is_file() for path in paths.values()) and not needs_checkpoint:
        print(f"Reusing {arm.name}.seed{seed}")
        return saved, paths
    if saved is not None and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["configuration"] != signature:
            raise ValueError(f"Incompatible checkpoint {checkpoint_path}")
        encoder = RobertaModel(RobertaConfig.from_dict(checkpoint["encoder_config"]), add_pooling_layer=False)
        model = ReviewModel(encoder, len(run.features), arm)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(run.device)
        del checkpoint
    else:
        if run.args.predict_only:
            raise FileNotFoundError(f"Missing predictions and a reusable checkpoint for {arm.name}.seed{seed}")
        model, summary = train(run, arm, hp, seed, peak, retain_weights=True)
        saved = {"configuration": signature, **summary}
        if run.args.save_checkpoints:
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save({
                "configuration": signature, "encoder_config": model.encoder.config.to_dict(),
                "state_dict": model.state_dict(),
            }, temporary)
            temporary.replace(checkpoint_path)
    export_model(run, model, arm, paths)
    write_json(summary_path, saved)
    del model
    if run.amp:
        torch.cuda.empty_cache()
    return saved, paths


def score_tests(run, files):
    results = {}
    for name in TEST_SPLITS:
        split = get_test(run, name)
        rows = read_rows(files[name])
        if [row["id"] for row in rows] != split.ids or any(
            row["row_id"] != i for i, row in enumerate(rows)
        ):
            raise ValueError(f"Predictions do not match the row order of {name}")
        scores = np.asarray([row["score"] for row in rows])
        scored = metrics(split.labels, scores)
        correct = (scores >= 0.5) == split.labels
        for key, mask in (("up_to_256", split.token_counts <= 256), ("over_256", split.token_counts > 256)):
            count = int(mask.sum())
            scored[f"{key}_n"] = count
            scored[f"{key}_accuracy"] = float(correct[mask].mean()) if count else None
        results[name] = scored
    return results


def mean_sd(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def verify_predictions_directory(run, selection, seeds):
    directory = run.args.predictions_dir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "extension1_manifest.json"
    expected = {
        "experiment": selection["experiment"], "hyperparameters": selection["hyperparameters"],
        "grl_peak": selection["grl_peak"], "seeds": sorted(seeds),
        "test_crc32": {name: checksum(run.args.data_dir / name / "test.jsonl") for name in TEST_SPLITS},
    }
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"Different experiment already uses {directory}; choose another --predictions-dir.")
    else:
        if any(directory.glob("roberta_*.seed*.jsonl")):
            raise ValueError(f"Existing seeded predictions in {directory}; choose another --predictions-dir.")
        write_json(path, expected)


def run_final(run, selection, arms, seeds, archive_name):
    verify_predictions_directory(run, selection, seeds)
    hp = Hyperparameters(**selection["hyperparameters"])
    paths = []
    summaries = {}
    for arm in arms:
        per_seed = []
        for seed in seeds:
            peak = selection["grl_peak"] if arm.dann else 0.0
            summary, outputs = matched_run(run, arm, hp, seed, peak)
            paths.extend(outputs.values())
            per_seed.append({"seed": seed, "best": summary["best"], "tests": score_tests(run, outputs)})
        metric_names = ("accuracy", "macro_f1", "roc_auc")
        aggregate = {k: mean_sd([row["best"]["source_dev"][k] for row in per_seed]) for k in metric_names}
        tests = {}
        for name in TEST_SPLITS:
            rows = [row["tests"][name] for row in per_seed]
            tests[name] = {k: mean_sd([row[k] for row in rows]) for k in metric_names}
            for key in ("up_to_256", "over_256"):
                count = rows[0][f"{key}_n"]
                tests[name][key] = {"n": count, "accuracy": (
                    mean_sd([row[f"{key}_accuracy"] for row in rows]) if count else None
                )}
        summaries[arm.name] = {"source_dev": aggregate, "tests": tests, "seeds": per_seed}
    write_json(run.args.output_dir / f"{archive_name}.json", summaries)
    archive = run.args.output_dir / f"{archive_name}.zip"
    temporary = archive.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path, arcname=path.name)
    temporary.replace(archive)
    print(f"Exported {len(paths)} dev/test files to {archive}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--stage", choices=("all", "search", "main", "length"), default="all")
    parser.add_argument("--mode", choices=MAIN_MODES, help="Run one arm of --stage main.")
    parser.add_argument("--seeds", nargs=3, type=int, default=BASE_SEEDS)
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--include-snapshot", action="store_true",
                        help="Add product rating count and rating deviation from the 2023 item snapshot.")
    parser.add_argument("--save-checkpoints", action="store_true", help="Keep best.pt for final runs.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--predict-only", action="store_true", help="Export from completed runs and kept checkpoints.")
    modes.add_argument("--smoke-test-only", action="store_true", help="Try the main arms on a few source rows.")
    parser.add_argument("--model", default=MODEL, help="RoBERTa model ID or local RoBERTa directory.")
    parser.add_argument("--revision", default=None, help="Model revision, default pinned for FacebookAI/roberta-base.")
    args = parser.parse_args()
    if len(set(args.seeds)) != 3:
        parser.error("--seeds requires three distinct seeds")
    if min(*args.seeds, args.search_seed) < 0 or max(*args.seeds, args.search_seed) >= 2**32:
        parser.error("Seeds must be between 0 and 2**32 - 1")
    if args.predict_only and args.stage == "search":
        parser.error("--predict-only requires a final stage")
    if args.mode is not None and args.stage != "main":
        parser.error("--mode is available with --stage main")
    if args.revision is None and args.model == MODEL:
        args.revision = REVISION
    return args


def subset(split, indices):
    selected = np.asarray(indices, dtype=np.int64)
    return Reviews(
        [split.ids[i] for i in selected], [split.tokens[i] for i in selected], split.token_counts[selected],
        None if split.metadata is None else split.metadata[selected],
        None if split.labels is None else split.labels[selected],
    )


def smoke_test(run):
    train_ids = [i for label in (0, 1) for i in np.flatnonzero(run.train.labels == label)[:4]]
    dev_ids = [i for label in (0, 1) for i in np.flatnonzero(run.dev.labels == label)[:4]]
    run.train = subset(run.train, train_ids)
    run.dev = subset(run.dev, dev_ids)
    run.auxiliary = subset(run.auxiliary, range(8))
    value = torch.ones(1, requires_grad=True)
    GradientReversal.apply(value, 0.3).sum().backward()
    torch.testing.assert_close(value.grad, torch.tensor([-0.3]))
    for arm in MAIN_ARMS:
        model, summary = train(
            run, arm, Hyperparameters(2e-5, 1, 4), run.args.search_seed,
            0.1 if arm.dann else 0.0, retain_weights=True,
        )
        assert len(summary["evaluations"]) == 2
        if arm.dann:
            assert summary["evaluations"][-1]["train_domain_accuracy"] is not None
        del model
    print("Smoke test passed for all three main arms.")


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu" and not (args.smoke_test_only or args.predict_only):
            raise SystemExit("CUDA is unavailable. Run on a GPU or pass --device cpu explicitly.")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in this PyTorch environment.")
    run = prepare_experiment(args, device)
    if args.smoke_test_only:
        smoke_test(run)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "search") and not args.predict_only:
        selection = run_search(run)
        if args.stage == "search":
            return
    else:
        path = args.output_dir / "selection.json"
        if not path.is_file():
            raise FileNotFoundError(f"Run --stage search first, or provide its selection.json in {args.output_dir}.")
        selection = json.loads(path.read_text(encoding="utf-8"))
        existing = selection["experiment"]
        current = run.manifest
        if args.predict_only:
            current = {**current, "precision": existing["precision"]}
            run.manifest = current
        if existing != current:
            raise ValueError("Selection settings differ from this run's data/model/precision.")

    arms, name = {
        "all": (MAIN_ARMS + LENGTH_ARMS, "predictions"),
        "main": (MAIN_ARMS, "predictions_main"),
        "length": ((TEXT, META, *LENGTH_ARMS), "predictions_length"),
    }[args.stage]
    if args.mode is not None:
        arms = (MAIN_MODES[args.mode],)
        name = f"predictions_{arms[0].name}"
    run_final(run, selection, arms, args.seeds, name)


if __name__ == "__main__":
    main()

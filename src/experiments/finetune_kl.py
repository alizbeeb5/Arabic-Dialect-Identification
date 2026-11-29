#!/usr/bin/env python3
"""E11-FT runner: frozen or fine-tuned AraBEST Layer 20 with the E11 KL head.

Commands, in the order scripts/run_E11-FT.sh calls them:
  draws      write the 1K training draws with E11-replication's rule
  features   extract frozen Layer 20 pooled features (draws, ADI-20 dev, Casablanca validation)
  smoke      tiny engineering run of every path, including a training-only overfit gate
  preflight  longest-clip memory checks, cached-vs-live features and a step-time estimate
  train      fit one arm and seed, then score the requested evaluation sets
  choose-lr  pick the encoder LR from the FT-0 selection runs on full ADI-20 dev
  predict    re-score a saved model without fitting

Evaluation sets are a closed list from the config (ADI-20 dev, Casablanca validation).
No command reads the Casablanca test split. See experiments/specs/E11-FT.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.analysis import paired_bootstrap as pb
from src.experiments import mfcc_svm_baseline as base
from src.models import acoustic_encoder as ae
from src.models.finetune_kl import (FinetuneKLModel, TapMeanPool, VariationalDialectHead, diagonal_kl,
                                    vib_terms)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/finetune_kl/E11-FT.json"
DEFAULT_DRAWS = ROOT / "results/E11-FT/manifests"
STAGES = ("smoke", "select", "report", "extend")
# Must be set before the first CUDA BLAS call for deterministic matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# ---------------------------------------------------------------- configuration

def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text())
    enc, opt = config["encoder"], config["optimization"]
    if (enc["checkpoint"] != ae.REPO_ID or enc["revision"] != ae.REVISION or enc["precision"] != "fp32"
            or enc["max_duration_sec"] is not None):
        raise ValueError("E11-FT needs the pinned full-clip FP32 AraBEST checkpoint")
    for name, spec in config["data"]["eval_sets"].items():
        if "test" in name.lower() or "test" in Path(spec["manifest"]).stem.lower():
            raise ValueError("Test manifests are sealed and cannot be evaluation sets")
    if opt["optimizer"] != "AdamW" or min(opt["updates"], opt["batch_size"]) < 1:
        raise ValueError("Only AdamW with a positive update and batch budget is supported")
    if not all(lr > 0 for lr in config["encoder_lr_grid"]):
        raise ValueError("Encoder learning rates must be positive")
    return config


def arm_spec(arm, config):
    """(fine-tune encoder, beta, training loop) for an arm name."""
    beta = config["head"]["beta_kl"]
    arms = {"FRZ-0": (False, 0.0, "shared"), "FRZ-KL": (False, beta, "shared"),
            "FT-0": (True, 0.0, "shared"), "FT-KL": (True, beta, "shared"),
            "REF-L20-0": (False, 0.0, "reference"), "REF-L20-KL": (False, beta, "reference")}
    if arm not in arms:
        raise ValueError(f"Unknown arm {arm}; choose from {sorted(arms)}")
    return arms[arm]


def labels_list():
    return pb.load_labels()


def all_seeds(config):
    s = config["seeds"]
    return [s["selection"], *s["report"], *s["extension"]]


def read_manifest(path, expected_sha256=None):
    path = Path(path)
    if expected_sha256 and base.ev.sha256_file(path) != expected_sha256:
        raise ValueError(f"Manifest checksum mismatch: {path}")
    return pb.read_jsonl(path)


def clip_digest(rows):
    return hashlib.sha256("\n".join(r["clip_id"] for r in rows).encode()).hexdigest()


def audio_root(config, data_root, key, override=None):
    return Path(override) if override else Path(data_root) / config["data"]["audio_roots"][key]


def eval_set(config, name, data_root, roots=None):
    """(rows, audio root, reference label indices) for a configured evaluation set."""
    sets = config["data"]["eval_sets"]
    if name not in sets:
        raise ValueError(f"Unknown evaluation set {name}; the config allows {sorted(sets)}")
    spec = sets[name]
    rows = read_manifest(ROOT / spec["manifest"], spec["sha256"])
    if len(rows) != spec["clips"]:
        raise ValueError(f"{name}: expected {spec['clips']} clips, found {len(rows)}")
    root = audio_root(config, data_root, spec["audio_root"], (roots or {}).get(spec["audio_root"]))
    return rows, root, pb.reference_ids(spec["reference_labels"], labels_list())


# ---------------------------------------------------------------- reproducibility

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # warn_only: a SpeechBrain kernel without a deterministic CUDA version warns instead of stopping.
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def run_seeds(seed):
    """Same derivation as src.experiments.acoustic_classifier.run_seeds (E11-replication)."""
    init_seed, shuffle_seed = np.random.SeedSequence(seed).generate_state(2)
    return int(init_seed), int(shuffle_seed)


def batch_schedule(n, seed, batch_size, updates):
    """E11's mini-batch order: repeated randperm passes, split without dropping the remainder."""
    generator = torch.Generator().manual_seed(run_seeds(seed)[1])
    batches = []
    while len(batches) < updates:
        batches.extend(b.tolist() for b in torch.randperm(n, generator=generator).split(batch_size))
    return batches[:updates]


def noise_draws(batches, seed, latent_dim):
    """Precomputed CPU noise, so frozen and fine-tuned arms get identical draws and resume is exact."""
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn((len(b), latent_dim), generator=generator) for b in batches]


def sha256_files(paths):
    return {str(Path(p).relative_to(ROOT)): base.ev.sha256_file(p) for p in paths}


def source_identity():
    files = [Path(__file__), ROOT / "src/models/finetune_kl.py", Path(ae.__file__),
             ROOT / "src/analysis/paired_bootstrap.py"]
    return {**base.git_state(), "sha256": sha256_files(files)}


def package_versions():
    found = {}
    for name in ("torch", "torchaudio", "speechbrain", "numpy", "soundfile"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def parameter_sha256(parameters):
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def peak_gpu_bytes(device):
    device = torch.device(device)
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


# ---------------------------------------------------------------- encoder and audio

def load_encoder(config, device, cache_root):
    """Pinned pretrained AraBEST. Tests replace this with a tiny random encoder."""
    feature_config = ae.FeatureConfig(layers=(config["encoder"]["tap"],), precision="fp32")
    return ae.AcousticEncoder.from_pretrained(feature_config, device=device, cache_dir=cache_root)


ENCODER_LOADER = load_encoder


def build_pool(config, device, cache_root):
    return TapMeanPool(ENCODER_LOADER(config, device, cache_root), config["encoder"]["tap"])


def load_wave(row, root, feature_config):
    """Audio-only boundary: labels and metadata never reach the model."""
    if row.get("preparation_status", "ok") != "ok":
        raise ValueError("Manifest declares an audio preparation failure")
    path = ae.resolve_audio_path(root, row["audio_path"])
    base.verify_audio(path, row)
    return ae.load_waveform(path, feature_config)


# ---------------------------------------------------------------- draws

def make_draws(train_rows, labels, seeds, pool=200, budget=1000):
    """E11-replication's rule, notebook cell 6: sample, take the first budget/20 per label, shuffle."""
    by_label = defaultdict(list)
    for row in train_rows:
        if row.get("split") == "train" and row.get("preparation_status", "ok") == "ok":
            by_label[row["label"]].append(row)
    if any(len(by_label[label]) < pool for label in labels):
        raise ValueError(f"The training manifest needs at least {pool} usable clips per dialect")
    draws = {}
    for seed in seeds:
        rng = random.Random(seed)
        by_dialect = [rng.sample(by_label[label], pool) for label in labels]
        rows = [row for label_rows in by_dialect for row in label_rows[:budget // len(labels)]]
        rng.shuffle(rows)
        if len({r["clip_id"] for r in rows}) != budget:
            raise ValueError(f"Duplicate training clip for seed {seed}")
        draws[seed] = rows
    return draws


def draw_path(draws_dir, seed):
    return Path(draws_dir) / f"train_1000_seed{seed}.jsonl"


def load_draw(draws_dir, seed):
    path = draw_path(draws_dir, seed)
    index = json.loads((Path(draws_dir) / "draws.json").read_text())
    rows = pb.read_jsonl(path)
    if clip_digest(rows) != index["seeds"][str(seed)]["clip_digest"]:
        raise ValueError(f"Draw {path} differs from draws.json")
    return rows


def cmd_draws(args):
    config = load_config(args.config)
    data = config["data"]
    train = read_manifest(ROOT / data["train_manifest"], data["train_manifest_sha256"])
    seeds = args.seeds or all_seeds(config)
    draws = make_draws(train, labels_list(), seeds, data["draw"]["per_label_pool"], data["draw"]["budget"])
    replication = None
    if args.replication_run:
        replication = json.loads((Path(args.replication_run) / "ordered_training_draws.json").read_text())
        replication = replication.get("1000", replication.get(1000, {}))
    out = Path(args.draws_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = {"rule": data["draw"]["rule"], "train_manifest_sha256": data["train_manifest_sha256"],
             "seeds": {}, "verified_against_replication": []}
    for seed, rows in draws.items():
        if replication and str(seed) in replication:
            if replication[str(seed)] != [r["clip_id"] for r in rows]:
                raise ValueError(f"Seed {seed} differs from E11-replication's ordered draw")
            index["verified_against_replication"].append(seed)
        base.write_jsonl(draw_path(out, seed), rows)
        index["seeds"][str(seed)] = {"clip_digest": clip_digest(rows), "clips": len(rows),
                                     "per_label": len(rows) // len(labels_list())}
    base.write_json(out / "draws.json", index)
    base.progress(f"Wrote {len(draws)} draws to {out}; verified against E11-replication: "
                  f"{index['verified_against_replication'] or 'none'}")
    return 0


# ---------------------------------------------------------------- frozen features

def feature_provenance(pool, rows, name, batch_size):
    enc = pool.encoder
    return {"set": name, "tap": pool.tap, "clip_digest": clip_digest(rows), "batch_size": batch_size,
            "checkpoint": enc.checkpoint, "checkpoint_files": enc.checkpoint["files"],
            "feature_config_sha256": enc.config.sha256(),
            "architecture": {k: getattr(enc.architecture, k) for k in ("d_model", "nhead", "num_layers", "d_ffn")}}


IDENTITY = ("tap", "clip_digest", "checkpoint_files", "feature_config_sha256", "architecture")
# Checkpoint content hashes cached features must come from. Tests swap in a tiny random encoder.
EXPECTED_CHECKPOINT_FILES = dict(ae.CHECKPOINT_SHA256)


def extract_features(pool, rows, root, name, out_path, batch_size=1, chunk=256):
    """Pooled Layer 20 for every row in manifest order; failures stay as NaN rows with ok=False."""
    pool.encoder.eval()
    dim = pool.encoder.architecture.d_model
    features = np.full((len(rows), dim), np.nan, dtype=np.float32)
    ok = np.zeros(len(rows), dtype=bool)
    frames = np.zeros(len(rows), dtype=np.int64)
    failures = []
    started = time.perf_counter()
    for start in range(0, len(rows), chunk):
        loaded = []
        for i in range(start, min(start + chunk, len(rows))):
            try:
                loaded.append((i, load_wave(rows[i], root, pool.encoder.config)))
            except (OSError, ValueError, RuntimeError) as error:
                failures.append({"clip_id": rows[i]["clip_id"], "status": "audio_error", "message": str(error)[:300]})
        loaded.sort(key=lambda item: item[1].numel())
        for b in range(0, len(loaded), batch_size):
            group = loaded[b:b + batch_size]
            with torch.inference_mode():
                pooled, n_frames = pool([wave for _, wave in group])
            idx = [i for i, _ in group]
            features[idx] = pooled.cpu().numpy()
            frames[idx] = n_frames.cpu().numpy()
            ok[idx] = True
        base.progress(f"[features {name}] {min(start + chunk, len(rows))}/{len(rows)}, "
                      f"failures={len(failures)}, {time.perf_counter() - started:.0f}s")
    if not np.isfinite(features[ok]).all():
        raise FloatingPointError(f"Nonfinite pooled features in {name}")
    provenance = feature_provenance(pool, rows, name, batch_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(temporary, clip_ids=np.array([r["clip_id"] for r in rows]), features=features, ok=ok,
             n_frames=frames, provenance=np.array(json.dumps(provenance, sort_keys=True)))
    os.replace(temporary, out_path)
    base.write_jsonl(out_path.with_suffix(".failures.jsonl"), failures)
    return features, ok


def load_features(path, rows, expected):
    """Cached features in manifest order. `expected` maps identity fields to required values."""
    with np.load(path, allow_pickle=False) as data:
        if data["clip_ids"].tolist() != [r["clip_id"] for r in rows]:
            raise ValueError(f"{path}: clip order differs from the manifest")
        provenance = json.loads(str(data["provenance"]))
        differs = [k for k, value in expected.items() if provenance.get(k) != value]
        if differs:
            raise ValueError(f"{path} was extracted with a different {', '.join(differs)}")
        return data["features"].copy(), data["ok"].copy(), provenance


def standardizer(raw, floor):
    """E11-replication's per-coordinate standardizer (float64 accumulation, SD floor)."""
    raw = raw.astype(np.float64)
    mean = raw.mean(axis=0)
    std = np.sqrt(np.maximum((raw ** 2).mean(axis=0) - mean ** 2, 0))
    return mean.astype(np.float32), np.maximum(std.astype(np.float32), floor)


def feature_file(runs_root, name):
    return Path(runs_root) / "features" / f"{name}.npz"


def expected_identity(config, rows):
    """What a cached file must match without loading the encoder: tap, clip order, checkpoint files."""
    return {"tap": config["encoder"]["tap"], "clip_digest": clip_digest(rows),
            "checkpoint_files": EXPECTED_CHECKPOINT_FILES}


def cmd_features(args):
    config = load_config(args.config)
    pool = build_pool(config, args.device, args.cache_root)
    roots = {"adi20": args.audio_root, "casablanca": args.casablanca_audio_root}
    jobs = []
    for seed in args.seeds or all_seeds(config):
        if draw_path(args.draws_dir, seed).exists():
            jobs.append((f"train_seed{seed}", load_draw(args.draws_dir, seed),
                         audio_root(config, args.data_root, config["data"]["train_audio_root"], roots["adi20"])))
    for name in args.sets:
        rows, root, _ = eval_set(config, name, args.data_root, roots)
        jobs.append((name, rows, root))
    for name, rows, root in jobs:
        path = feature_file(args.runs_root, name)
        if path.exists():
            live = feature_provenance(pool, rows, name, args.batch_size)
            load_features(path, rows, {k: live[k] for k in IDENTITY})
            base.progress(f"[features {name}] cached at {path}")
            continue
        extract_features(pool, rows, root, name, path, args.batch_size)
    return 0


# ---------------------------------------------------------------- training loops

def fit_head_shared(head, x, y, seed, beta, config, device):
    """Frozen arms: the same batch-32 schedule and noise as the fine-tuned arms."""
    o = config["optimization"]
    optimizer = torch.optim.AdamW(head.parameters(), lr=o["head_lr"], betas=tuple(o["betas"]), eps=o["eps"],
                                  weight_decay=o["head_weight_decay"])
    batches = batch_schedule(len(y), seed, o["batch_size"], o["updates"])
    noise = noise_draws(batches, seed + o["noise_seed_offset"], config["head"]["latent_dim"])
    curve = []
    head.train()
    for update, (batch, epsilon) in enumerate(zip(batches, noise), start=1):
        idx = torch.as_tensor(batch, device=device)
        optimizer.zero_grad(set_to_none=True)
        ce, kl = vib_terms(head, x[idx], y[idx], epsilon.to(device))
        (ce + beta * kl).mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), o["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        if update % o["log_every"] == 0 or update == len(batches):
            curve.append({"update": update, "ce": float(ce.mean()), "kl": float(kl.mean()),
                          "loss": float((ce + beta * kl).mean()), "grad_norm": float(norm)})
    return curve


def fit_head_reference(head, x, y, seed, beta, config, device):
    """REF-L20: E11-replication's head loop (batch 256, device noise generator)."""
    ref, o = config["reference"], config["optimization"]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    noise = torch.Generator(device=device).manual_seed(seed + o["noise_seed_offset"])
    batches = batch_schedule(len(y), seed, ref["batch_size"], ref["updates"])
    head.train()
    curve = []
    for update, batch in enumerate(batches, start=1):
        positions = torch.as_tensor(batch, device=device)
        optimizer.zero_grad(set_to_none=True)
        mean, logvar = head.posterior(x.index_select(0, positions))
        epsilon = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=noise)
        latent = mean + logvar.mul(0.5).exp() * epsilon
        ce = F.cross_entropy(head.classifier(latent), y.index_select(0, positions))
        kl = diagonal_kl(mean, logvar).mean()
        (ce + beta * kl).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), o["gradient_clip_norm"])
        optimizer.step()
        if update % o["log_every"] == 0 or update == len(batches):
            curve.append({"update": update, "ce": float(ce), "kl": float(kl), "loss": float(ce + beta * kl)})
    return curve


def gradient_check(model):
    nonzero = lambda params: sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)
    summary = {"head_parameters_with_nonzero_gradient": nonzero(model.head.parameters()),
               "encoder_parameters_with_nonzero_gradient": nonzero(model.pool.encoder.parameters())}
    if not summary["head_parameters_with_nonzero_gradient"]:
        raise RuntimeError("The head received no gradient")
    if model.finetune != bool(summary["encoder_parameters_with_nonzero_gradient"]):
        raise RuntimeError("Encoder gradients do not match the arm's freezing")
    return summary


def fit_finetuned(model, waves, y, seed, beta, encoder_lr, config, out, resume=False, identity=None):
    """Fine-tuned arms: one clip per forward, gradients accumulated to the batch, resumable."""
    o = config["optimization"]
    device = model.feature_mean.device
    optimizer = torch.optim.AdamW(model.parameter_groups(o["head_lr"], o["head_weight_decay"], encoder_lr,
                                                         o["encoder_weight_decay"]),
                                  betas=tuple(o["betas"]), eps=o["eps"])
    batches = batch_schedule(len(y), seed, o["batch_size"], o["updates"])
    noise = noise_draws(batches, seed + o["noise_seed_offset"], config["head"]["latent_dim"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    start, curve, connectivity = 0, [], None
    checkpoint = Path(out) / "resume.pt"
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("resume.pt belongs to a different arm, seed, LR, draw or source")
        model.load_trainable_state(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        start, curve, connectivity = state["update"], state["curve"], state["connectivity"]
        base.progress(f"Resumed at update {start}")
    model.train()
    tick = time.perf_counter()
    for update in range(start, len(batches)):
        batch, epsilon = batches[update], noise[update].to(device)
        optimizer.zero_grad(set_to_none=True)
        ce_sum = kl_sum = 0.0
        for j, i in enumerate(batch):
            ce, kl = vib_terms(model.head, model.features([waves[i]]), y[i:i + 1], epsilon[j:j + 1])
            loss = (ce + beta * kl).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {update + 1}, clip position {i}")
            (loss / len(batch)).backward()
            ce_sum, kl_sum = ce_sum + ce.item(), kl_sum + kl.item()
        if connectivity is None:
            connectivity = gradient_check(model)
        norm = torch.nn.utils.clip_grad_norm_(trainable, o["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        done = update + 1
        if done % o["log_every"] == 0 or done == len(batches):
            curve.append({"update": done, "ce": ce_sum / len(batch), "kl": kl_sum / len(batch),
                          "loss": (ce_sum + beta * kl_sum) / len(batch), "grad_norm": float(norm),
                          "seconds": time.perf_counter() - tick})
            base.write_jsonl(Path(out) / "learning_curve.jsonl", curve)
            base.progress(f"update {done}/{len(batches)} ce={ce_sum / len(batch):.4f} "
                          f"kl={kl_sum / len(batch):.3f} grad={float(norm):.3f}")
        if done % o["checkpoint_every"] == 0 or done == len(batches):
            atomic_save(checkpoint, {
                "identity": identity, "update": done, "model": model.trainable_state(),
                "optimizer": optimizer.state_dict(), "curve": curve, "connectivity": connectivity,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
    return curve, connectivity


# ---------------------------------------------------------------- scoring

def prediction_row(clip_id, labels, logits=None, kl=None, status="ok", message=None):
    if logits is None:
        return {"clip_id": clip_id, "status": status, "predicted_label": None, "message": message}
    scores = [float(v) for v in logits]
    return {"clip_id": clip_id, "status": "ok", "predicted_label": labels[int(np.argmax(scores))],
            "logits": scores, "kl_nats": float(kl)}


@torch.no_grad()
def predict_cached(head, x, ok, rows, mean, std, labels, device):
    head.eval()
    out = [prediction_row(r["clip_id"], labels, status="audio_error") for r in rows]
    idx = np.flatnonzero(ok)
    for start in range(0, len(idx), 1024):
        chunk = idx[start:start + 1024]
        z = torch.as_tensor((x[chunk] - mean) / std, device=device)
        posterior_mean, logvar = head.posterior(z)
        logits, kl = head.classifier(posterior_mean), diagonal_kl(posterior_mean, logvar)
        for k, i in enumerate(chunk):
            out[i] = prediction_row(rows[i]["clip_id"], labels, logits[k].cpu().numpy(), kl[k].item())
    return out


@torch.no_grad()
def predict_live(model, rows, root, labels):
    model.eval()
    out = []
    for n, row in enumerate(rows, start=1):
        try:
            wave = load_wave(row, root, model.pool.encoder.config)
        except (OSError, ValueError, RuntimeError) as error:
            out.append(prediction_row(row["clip_id"], labels, status="audio_error", message=str(error)[:300]))
            continue
        try:
            posterior_mean, logvar = model.head.posterior(model.features([wave]))
            logits, kl = model.head.classifier(posterior_mean)[0], diagonal_kl(posterior_mean, logvar)[0]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite logits")
            out.append(prediction_row(row["clip_id"], labels, logits.cpu().numpy(), kl.item()))
        except (RuntimeError, FloatingPointError) as error:
            out.append(prediction_row(row["clip_id"], labels, status="inference_error", message=str(error)[:300]))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if n % 1000 == 0 or n == len(rows):
            base.progress(f"[predict] {n}/{len(rows)}")
    return out


def write_scores(out, name, rows, predictions, labels, refs):
    base.write_jsonl(Path(out) / f"predictions_{name}.jsonl", predictions)
    truth = [labels.index(r["label"]) for r in rows]
    pred = [labels.index(p["predicted_label"]) if p["status"] == "ok" else pb.FAILED for p in predictions]
    metrics = pb.score(truth, pred, labels, refs)
    kls = [p["kl_nats"] for p in predictions if p["status"] == "ok"]
    metrics["mean_posterior_kl_nats"] = float(np.mean(kls)) if kls else None
    metrics["failures"] = {s: sum(p["status"] == s for p in predictions) for s in ("audio_error", "inference_error")}
    base.write_json(Path(out) / f"metrics_{name}.json", metrics)
    return {k: metrics[k] for k in ("accuracy", "macro_f1", "coverage", "mean_posterior_kl_nats")}


# ---------------------------------------------------------------- one arm

def run_name(arm, seed, stage, encoder_lr):
    return f"{arm}_seed{seed}" + (f"_lr{encoder_lr:g}" if stage == "select" else "")


def selected_lr(path, config):
    selection = json.loads(Path(path).read_text())
    if selection["encoder_lr"] not in config["encoder_lr_grid"] or selection["seed"] != config["seeds"]["selection"]:
        raise ValueError(f"{path} is not a valid selection for this config")
    return selection["encoder_lr"]


def check_stage(stage, arm, seed, eval_names, encoder_lr, config):
    seeds = config["seeds"]
    if stage == "select":
        if arm != "FT-0" or seed != seeds["selection"] or encoder_lr not in config["encoder_lr_grid"]:
            raise ValueError("Selection trains FT-0 with the selection seed and a grid LR")
        if list(eval_names) != ["dev"]:
            raise ValueError("Selection runs are scored on ADI-20 dev only, never on Casablanca")
    elif stage == "report" and seed not in seeds["report"]:
        raise ValueError(f"Report seeds are {seeds['report']}")
    elif stage == "extend" and seed not in seeds["extension"]:
        raise ValueError(f"Extension seeds are {seeds['extension']}")


def run_arm(*, config, arm, seed, stage, train_rows, train_x, train_root, evals, out, device,
            cache_root=None, encoder_lr=None, resume=False):
    """Fit one arm and seed and score every evaluation set.

    evals: {name: (rows, audio_root, refs, cached (x, ok) or None)}. Frozen arms need cached
    features; fine-tuned arms read audio. Returns the run record.
    """
    finetune, beta, loop = arm_spec(arm, config)
    if finetune and encoder_lr is None:
        raise ValueError("Fine-tuned arms need an encoder learning rate")
    labels = labels_list()
    out = Path(out)
    # resume: continue from resume.pt if this run directory has one, otherwise start it.
    out.mkdir(parents=True, exist_ok=resume)
    started = time.perf_counter()
    gpu = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None
    record = {"status": "starting", "arm": arm, "seed": seed, "stage": stage, "finetune": finetune,
              "beta_kl": beta, "training_loop": loop, "encoder_lr": encoder_lr if finetune else None,
              "train_clip_digest": clip_digest(train_rows), "source": source_identity(),
              "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
              "environment": {"python": platform.python_version(), "packages": package_versions(),
                              "device": str(device), "gpu": gpu,
                              "deterministic_algorithms": "warn_only", "matmul_tf32": False}}
    base.write_json(out / "config.json", {**config, "run": {k: record[k] for k in (
        "arm", "seed", "stage", "finetune", "beta_kl", "training_loop", "encoder_lr")}})
    base.write_json(out / "run_record.json", record)
    try:
        if not np.isfinite(train_x).all():
            raise ValueError("Every training clip needs frozen features for standardization")
        mean, std = standardizer(train_x, config["preprocessing"]["std_floor"])
        np.savez(out / "standardization.npz", mean=mean, std=std)
        record["standardization_sha256"] = hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest()
        y = torch.as_tensor([labels.index(r["label"]) for r in train_rows], device=device)
        seed_everything(seed)
        latent = config["head"]["latent_dim"]
        if not finetune:
            torch.manual_seed(seed)
            head = VariationalDialectHead(train_x.shape[1], latent, len(labels)).to(device)
            x = torch.as_tensor((train_x - mean) / std, device=device)
            fit = fit_head_shared if loop == "shared" else fit_head_reference
            tick = time.perf_counter()
            curve = fit(head, x, y, seed, beta, config, device)
            record["train_seconds"] = time.perf_counter() - tick
            base.write_jsonl(out / "learning_curve.jsonl", curve)
            torch.save({"arm": arm, "seed": seed, "labels": labels, "head": head.state_dict(),
                        "feature_mean": torch.from_numpy(mean), "feature_std": torch.from_numpy(std),
                        "train_clip_digest": record["train_clip_digest"], "source": record["source"]},
                       out / "model.pt")
            record["metrics"] = {}
            for name, (rows, _, refs, cached) in evals.items():
                if cached is None:
                    raise ValueError(f"Frozen arm {arm} needs cached {name} features")
                predictions = predict_cached(head, cached[0], cached[1], rows, mean, std, labels, device)
                record["metrics"][name] = write_scores(out, name, rows, predictions, labels, refs)
        else:
            pool = build_pool(config, device, cache_root)
            torch.manual_seed(seed)
            head = VariationalDialectHead(pool.encoder.architecture.d_model, latent, len(labels))
            model = FinetuneKLModel(pool, mean, std, head, finetune=True).to(device)
            model.pool.encoder.to(device)
            named = lambda: sorted(model.pool.encoder.model.named_parameters())
            record["encoder_parameters_before"] = parameter_sha256(named())
            record["trainable_parameters"] = {"encoder": sum(p.numel() for p in model.encoder_parameters()),
                                              "head": sum(p.numel() for p in model.head.parameters())}
            waves = [load_wave(r, train_root, pool.encoder.config) for r in train_rows]
            identity = {"arm": arm, "seed": seed, "encoder_lr": encoder_lr, "train": record["train_clip_digest"],
                        "source": record["source"]["sha256"], "config": record["config_sha256"]}
            tick = time.perf_counter()
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            curve, connectivity = fit_finetuned(model, waves, y, seed, beta, encoder_lr, config, out,
                                                resume=resume, identity=identity)
            record["train_seconds"] = time.perf_counter() - tick
            record["peak_gpu_allocated_bytes_training"] = peak_gpu_bytes(device)
            record["gradients_first_update"] = connectivity
            record["encoder_parameters_after"] = parameter_sha256(named())
            if record["encoder_parameters_after"] == record["encoder_parameters_before"]:
                raise RuntimeError("Fine-tuned encoder parameters did not change")
            atomic_save(out / "model.pt", {"arm": arm, "seed": seed, "labels": labels, "encoder_lr": encoder_lr,
                                           "model": model.trainable_state(), "identity": identity,
                                           "source": record["source"]})
            (out / "resume.pt").unlink(missing_ok=True)
            del waves
            record["metrics"] = {}
            for name, (rows, root, refs, _) in evals.items():
                tick = time.perf_counter()
                predictions = predict_live(model, rows, root, labels)
                record["metrics"][name] = write_scores(out, name, rows, predictions, labels, refs)
                record.setdefault("eval_seconds", {})[name] = time.perf_counter() - tick
        record["model_sha256"] = base.ev.sha256_file(out / "model.pt")
        record["status"] = "completed"
        return record
    except BaseException as error:
        record.update(status="failed", error_type=type(error).__name__, message=str(error)[:1000])
        raise
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        record["peak_gpu_allocated_bytes"] = peak_gpu_bytes(device)
        record["peak_rss_mib"] = base.peak_rss_mib()
        base.write_json(out / "run_record.json", record)


def cached_or_none(runs_root, name, rows, needed, config):
    if not needed:
        return None
    path = feature_file(runs_root, name)
    if not path.exists():
        raise FileNotFoundError(f"Run the features stage first: {path} is missing")
    x, ok, _ = load_features(path, rows, expected_identity(config, rows))
    return x, ok


def encoder_lr_for(args, config, finetune):
    """Selection runs name their grid LR; report and extend runs must read selection.json."""
    if not finetune:
        if args.encoder_lr is not None:
            raise ValueError("Frozen arms take no encoder learning rate")
        return None
    if args.stage == "select":
        if args.encoder_lr is None:
            raise ValueError("Selection runs need --encoder-lr from the grid")
        return args.encoder_lr
    if args.encoder_lr is not None or args.selection is None:
        raise ValueError("Report and extend runs take the LR from --selection selection.json only")
    return selected_lr(args.selection, config)


def cmd_train(args):
    config = load_config(args.config)
    finetune, _, _ = arm_spec(args.arm, config)
    encoder_lr = encoder_lr_for(args, config, finetune)
    check_stage(args.stage, args.arm, args.seed, args.eval, encoder_lr, config)
    roots = {"adi20": args.audio_root, "casablanca": args.casablanca_audio_root}
    train_rows = load_draw(args.draws_dir, args.seed)
    train_x, train_ok = cached_or_none(args.runs_root, f"train_seed{args.seed}", train_rows, True, config)
    if not train_ok.all():
        raise ValueError("Training clips failed feature extraction; the draw must be fully usable")
    evals = {}
    for name in args.eval:
        rows, root, refs = eval_set(config, name, args.data_root, roots)
        evals[name] = (rows, root, refs, cached_or_none(args.runs_root, name, rows, not finetune, config))
    out = Path(args.runs_root) / args.stage / run_name(args.arm, args.seed, args.stage, encoder_lr)
    record = run_arm(config=config, arm=args.arm, seed=args.seed, stage=args.stage, train_rows=train_rows,
                     train_x=train_x, train_root=audio_root(config, args.data_root, "adi20", roots["adi20"]),
                     evals=evals, out=out, device=args.device, cache_root=args.cache_root,
                     encoder_lr=encoder_lr, resume=args.resume)
    base.progress(f"{args.arm} seed {args.seed}: {json.dumps(record['metrics'])}")
    return 0


def cmd_choose_lr(args):
    config = load_config(args.config)
    seed = config["seeds"]["selection"]
    candidates = []
    for lr in config["encoder_lr_grid"]:
        path = Path(args.runs_root) / "select" / run_name("FT-0", seed, "select", lr) / "run_record.json"
        record = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
        entry = {"encoder_lr": lr, "status": record.get("status")}
        if record.get("status") == "completed":
            entry.update({k: record["metrics"]["dev"][k] for k in ("macro_f1", "accuracy")})
        candidates.append(entry)
    if any(c["status"] == "missing" for c in candidates):
        raise ValueError(f"Run every selection LR first: {candidates}")
    usable = [c for c in candidates if c["status"] == "completed"]
    if not usable:
        raise ValueError("No selection run completed")
    best = max(usable, key=lambda c: (c["macro_f1"], c["accuracy"], -c["encoder_lr"]))
    selection = {"encoder_lr": best["encoder_lr"], "seed": seed, "arm": "FT-0", "split": "ADI-20 dev (10,806 clips)",
                 "criterion": "highest dev macro-F1, then accuracy, then lower LR; failed runs excluded",
                 "candidates": candidates}
    base.write_json(Path(args.runs_root) / "selection.json", selection)
    if args.results_dir:
        Path(args.results_dir).mkdir(parents=True, exist_ok=True)
        base.write_json(Path(args.results_dir) / "selection.json", selection)
    base.progress(f"Selected encoder LR {best['encoder_lr']:g}")
    return 0


# ---------------------------------------------------------------- preflight and smoke

def measure(device, fn):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    tick = time.perf_counter()
    item = {}
    try:
        item.update(fn() or {})
        item["status"] = "ok"
    except Exception as error:  # noqa: BLE001 - preflight records every failure
        item.update(status="failed", error_type=type(error).__name__, message=str(error)[:500])
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        item["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    item["seconds"] = time.perf_counter() - tick
    return item


def cmd_preflight(args):
    config = load_config(args.config)
    labels = labels_list()
    roots = {"adi20": args.audio_root, "casablanca": args.casablanca_audio_root}
    train_root = audio_root(config, args.data_root, "adi20", roots["adi20"])
    seeds = [s for s in all_seeds(config) if draw_path(args.draws_dir, s).exists()]
    draws = {s: load_draw(args.draws_dir, s) for s in seeds}
    if not draws:
        raise FileNotFoundError("Run the draws stage first")
    seed_everything(0)
    pool = build_pool(config, args.device, args.cache_root)
    dim = pool.encoder.architecture.d_model
    torch.manual_seed(0)
    model = FinetuneKLModel(pool, np.zeros(dim), np.ones(dim),
                            VariationalDialectHead(dim, config["head"]["latent_dim"], len(labels)), True).to(args.device)
    initial = copy.deepcopy(model.trainable_state())
    o = config["optimization"]
    optimizer = torch.optim.AdamW(model.parameter_groups(o["head_lr"], o["head_weight_decay"],
                                                         max(config["encoder_lr_grid"]), o["encoder_weight_decay"]))
    checks = []
    longest = max((r for rows in draws.values() for r in rows), key=lambda r: r["duration_sec"])

    def train_step(rows):
        def step():
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for row in rows:
                ce, kl = vib_terms(model.head, model.features([load_wave(row, train_root, pool.encoder.config)]),
                                   torch.tensor([labels.index(row["label"])], device=args.device),
                                   torch.zeros(1, config["head"]["latent_dim"], device=args.device))
                ((ce + config["head"]["beta_kl"] * kl).sum() / len(rows)).backward()
            optimizer.step()  # allocates AdamW moments, not just gradients
            return {"clips": len(rows), "audio_sec": sum(r["duration_sec"] for r in rows)}
        return step

    item = measure(args.device, train_step([longest]))
    checks.append({"check": "longest_training_clip_step", "clip_id": longest["clip_id"],
                   "duration_sec": longest["duration_sec"], **item})
    typical = draws[seeds[0]][:args.timing_clips]
    item = measure(args.device, train_step(typical))
    checks.append({"check": "typical_training_steps", **item})
    if item["status"] == "ok":
        per_audio_sec = item["seconds"] / max(item["audio_sec"], 1e-9)
        mean_draw_sec = np.mean([sum(r["duration_sec"] for r in rows) for rows in draws.values()])
        exposures = o["updates"] * o["batch_size"] / config["data"]["draw"]["budget"]
        checks[-1]["estimated_training_hours_per_run"] = per_audio_sec * mean_draw_sec * exposures / 3600
    for name in config["data"]["eval_sets"]:
        rows, root, _ = eval_set(config, name, args.data_root, roots)
        ok_rows = [r for r in rows if r.get("preparation_status", "ok") == "ok"]
        row = max(ok_rows, key=lambda r: r["duration_sec"])

        def infer(row=row, root=root):
            model.eval()
            with torch.no_grad():
                model.features([load_wave(row, root, pool.encoder.config)])
        item = measure(args.device, infer)
        checks.append({"check": f"longest_{name}_clip_inference", "clip_id": row["clip_id"],
                       "duration_sec": row["duration_sec"], **item})
        sample = ok_rows[:args.timing_clips]

        def timed(sample=sample, root=root):
            model.eval()
            with torch.no_grad():
                for r in sample:
                    model.features([load_wave(r, root, pool.encoder.config)])
            return {"clips": len(sample), "audio_sec": sum(r["duration_sec"] for r in sample)}
        item = measure(args.device, timed)
        if item["status"] == "ok":
            item["estimated_hours_full_set"] = (item["seconds"] / item["audio_sec"]
                                                * sum(r["duration_sec"] for r in ok_rows) / 3600)
        checks.append({"check": f"{name}_inference_timing", **item})
    model.load_trainable_state(initial)
    cache = feature_file(args.runs_root, f"train_seed{seeds[0]}")
    if cache.exists():
        def compare():
            x, ok, _ = load_features(cache, draws[seeds[0]], expected_identity(config, draws[seeds[0]]))
            model.eval()
            diffs = []
            with torch.no_grad():
                for i, row in enumerate(draws[seeds[0]][:args.cache_check_clips]):
                    pooled, _ = model.pool([load_wave(row, train_root, pool.encoder.config)])
                    diffs.append(float(np.abs(pooled.cpu().numpy()[0] - x[i]).max()))
            if max(diffs) > 1e-4:
                raise ValueError(f"Cached and live features differ by {max(diffs):.2e} (> 1e-4)")
            return {"clips": len(diffs), "max_abs_difference": max(diffs)}
        checks.append({"check": "cached_vs_live_features", **measure(args.device, compare)})
    else:
        checks.append({"check": "cached_vs_live_features", "status": "skipped",
                       "message": "run the features stage, then preflight again"})
    out = Path(args.runs_root) / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    passed = all(c["status"] in ("ok", "skipped") for c in checks)
    base.write_json(out / "preflight.json", {"passed": passed, "checks": checks, "device": str(args.device),
                                             "gpu": torch.cuda.get_device_name(args.device)
                                             if torch.device(args.device).type == "cuda" else None,
                                             "source": source_identity()})
    base.progress(f"Preflight {'passed' if passed else 'FAILED'}: {out / 'preflight.json'}")
    return 0 if passed else 1


def smallest_per_label(rows, labels, count):
    chosen = []
    for label in labels:
        candidates = sorted((r for r in rows if r["label"] == label and r.get("preparation_status", "ok") == "ok"),
                            key=lambda r: (r["duration_sec"], r["clip_id"]))
        chosen.extend(candidates[:count])
    return chosen


def cmd_smoke(args):
    """Engineering check on tiny subsets. Not a result; numbers here mean nothing."""
    config = copy.deepcopy(load_config(args.config))
    labels = labels_list()
    roots = {"adi20": args.audio_root, "casablanca": args.casablanca_audio_root}
    train_root = audio_root(config, args.data_root, "adi20", roots["adi20"])
    seed = config["seeds"]["report"][0]
    out = Path(args.runs_root) / "smoke" / time.strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    draw = load_draw(args.draws_dir, seed)
    train = [r for label in labels for r in [x for x in draw if x["label"] == label][:2]]
    evals_rows = {}
    for name in config["data"]["eval_sets"]:
        rows, root, refs = eval_set(config, name, args.data_root, roots)
        refs_names = {labels[i] for i in refs}
        evals_rows[name] = (smallest_per_label([r for r in rows if r["label"] in refs_names], labels, 1), root, refs)
    config["optimization"].update(updates=args.updates, batch_size=8, checkpoint_every=2, log_every=1)
    config["reference"].update(updates=args.updates, batch_size=16)
    seed_everything(seed)
    pool = build_pool(config, args.device, args.cache_root)
    feats = {"train": extract_features(pool, train, train_root, "smoke_train", out / "features/smoke_train.npz")}
    for name, (rows, root, _) in evals_rows.items():
        feats[name] = extract_features(pool, rows, root, f"smoke_{name}", out / f"features/smoke_{name}.npz")
    del pool
    report = {"result_role": "engineering_smoke_not_a_result", "seed": seed, "train_clips": len(train),
              "eval_clips": {k: len(v[0]) for k, v in evals_rows.items()}, "arms": {}}
    evals = {name: (rows, root, refs, feats[name]) for name, (rows, root, refs) in evals_rows.items()}
    for arm in ("FRZ-0", "FRZ-KL", "REF-L20-KL", "FT-KL"):
        record = run_arm(config=config, arm=arm, seed=seed, stage="smoke", train_rows=train,
                         train_x=feats["train"][0], train_root=train_root, evals=evals, out=out / arm,
                         device=args.device, cache_root=args.cache_root,
                         encoder_lr=max(config["encoder_lr_grid"]) if arm.startswith("FT") else None)
        report["arms"][arm] = {"status": record["status"], "metrics": record["metrics"]}
    # Reload the fine-tuned model from model.pt alone and re-score one set: logits must match.
    first = next(iter(evals_rows))
    reloaded = predict_saved(out / "FT-KL" / "model.pt", config, evals_rows[first][0], evals_rows[first][1],
                             args.device, args.cache_root)
    saved = pb.read_jsonl(out / "FT-KL" / f"predictions_{first}.jsonl")
    gap = max((np.abs(np.array(a["logits"]) - np.array(b["logits"])).max()
               for a, b in zip(saved, reloaded) if a["status"] == "ok"), default=0.0)
    report["reload_max_abs_logit_difference"] = float(gap)
    report["overfit_gate"] = overfit_gate(config, train, labels, train_root, args, out / "overfit_check.json")
    report["passed"] = (all(a["status"] == "completed" for a in report["arms"].values()) and gap <= 1e-4
                        and report["overfit_gate"]["passed"])
    base.write_json(out / "smoke.json", report)
    base.progress(f"Smoke {'passed' if report['passed'] else 'FAILED'}: {out / 'smoke.json'}")
    return 0 if report["passed"] else 1


def overfit_gate(config, train, labels, root, args, output, max_updates=60):
    """Training-only check that fine-tuning can fit one clip per label (arm C's gate)."""
    rows = smallest_per_label(train, labels, 1)
    pool = build_pool(config, args.device, args.cache_root)
    dim = pool.encoder.architecture.d_model
    with torch.no_grad():
        x = np.stack([pool([load_wave(r, root, pool.encoder.config)])[0].cpu().numpy()[0] for r in rows])
    mean, std = standardizer(x, config["preprocessing"]["std_floor"])
    torch.manual_seed(0)
    head = VariationalDialectHead(dim, config["head"]["latent_dim"], len(labels))
    model = FinetuneKLModel(pool, mean, std, head, True).to(args.device)
    o = config["optimization"]
    optimizer = torch.optim.AdamW(model.parameter_groups(o["head_lr"], o["head_weight_decay"],
                                                         min(config["encoder_lr_grid"]), o["encoder_weight_decay"]))
    waves = [load_wave(r, root, pool.encoder.config) for r in rows]
    y = torch.tensor([labels.index(r["label"]) for r in rows], device=args.device)
    initial, record = None, {}
    for step in range(1, max_updates + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for i, wave in enumerate(waves):
            loss = F.cross_entropy(model([wave]), y[i:i + 1])
            (loss / len(waves)).backward()
            total += float(loss) / len(waves)
        optimizer.step()
        initial = total if initial is None else initial
        model.eval()
        with torch.no_grad():
            accuracy = float(np.mean([int(model([w]).argmax()) == int(y[i]) for i, w in enumerate(waves)]))
        record = {"passed": accuracy == 1.0 and total <= 0.1 * initial, "updates": step, "initial_loss": initial,
                  "final_loss": total, "accuracy": accuracy, "clip_ids": [r["clip_id"] for r in rows],
                  "training_only": True}
        if record["passed"]:
            break
    base.write_json(output, record)
    return record


def predict_saved(model_path, config, rows, root, device, cache_root):
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    labels = labels_list()
    if saved["labels"] != labels:
        raise ValueError("Saved labels differ from configs/labels.json")
    finetune = "model" in saved
    state = saved["model"] if finetune else {"head": saved["head"], "feature_mean": saved["feature_mean"],
                                             "feature_std": saved["feature_std"]}
    pool = build_pool(config, device, cache_root)
    dim = pool.encoder.architecture.d_model
    model = FinetuneKLModel(pool, np.zeros(dim), np.ones(dim),
                            VariationalDialectHead(dim, config["head"]["latent_dim"], len(labels)), finetune).to(device)
    model.load_trainable_state(state)
    return predict_live(model, rows, root, labels)


def cmd_predict(args):
    config = load_config(args.config)
    roots = {"adi20": args.audio_root, "casablanca": args.casablanca_audio_root}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    labels = labels_list()
    for name in args.eval:
        rows, root, refs = eval_set(config, name, args.data_root, roots)
        predictions = predict_saved(args.model, config, rows, root, args.device, args.cache_root)
        metrics = write_scores(args.output_dir, name, rows, predictions, labels, refs)
        base.progress(f"{name}: {json.dumps(metrics)}")
    base.write_json(args.output_dir / "prediction_record.json",
                    {"fit_performed": False, "model_sha256": base.ev.sha256_file(args.model),
                     "source": source_identity()})
    return 0


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, data=True):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--draws-dir", type=Path, default=DEFAULT_DRAWS)
        if data:
            p.add_argument("--data-root", type=Path, required=True)
            p.add_argument("--runs-root", type=Path, required=True)
            p.add_argument("--audio-root", type=Path, help="ADI-20 audio folder (default under --data-root)")
            p.add_argument("--casablanca-audio-root", type=Path, help="Casablanca audio folder")
            p.add_argument("--cache-root", type=Path, help="Hugging Face download cache")
            p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p = sub.add_parser("draws")
    common(p, data=False)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--replication-run", type=Path, help="E11-replication output with ordered_training_draws.json")
    p = sub.add_parser("features")
    common(p)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--sets", nargs="*", default=["dev", "casablanca_validation"])
    p.add_argument("--batch-size", type=int, default=1)
    p = sub.add_parser("smoke")
    common(p)
    p.add_argument("--updates", type=int, default=4)
    p = sub.add_parser("preflight")
    common(p)
    p.add_argument("--timing-clips", type=int, default=20)
    p.add_argument("--cache-check-clips", type=int, default=50)
    p = sub.add_parser("train")
    common(p)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stage", choices=("select", "report", "extend"), required=True)
    p.add_argument("--eval", type=lambda s: s.split(","), default=["dev", "casablanca_validation"])
    p.add_argument("--encoder-lr", type=float)
    p.add_argument("--selection", type=Path, help="selection.json from choose-lr (report and extend)")
    p.add_argument("--resume", action="store_true", help="continue this arm's existing run directory")
    p = sub.add_parser("choose-lr")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, default=ROOT / "results/E11-FT")
    p = sub.add_parser("predict")
    common(p)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--eval", type=lambda s: s.split(","), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    commands = {"draws": cmd_draws, "features": cmd_features, "smoke": cmd_smoke, "preflight": cmd_preflight,
                "train": cmd_train, "choose-lr": cmd_choose_lr, "predict": cmd_predict}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

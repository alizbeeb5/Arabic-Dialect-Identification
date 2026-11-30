"""E11-FT checks on a tiny random encoder and synthetic audio (CPU only).

The E11-replication reference functions below are copied from
notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb so the runner is checked
against the notebook's exact draw rule, batch order and bootstrap.
"""
import copy
import hashlib
import json
import random
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from src.analysis import paired_bootstrap as pb
from src.experiments import finetune_kl as fk
from src.models import acoustic_encoder as ae
from src.models.finetune_kl import FinetuneKLModel, TapMeanPool, VariationalDialectHead, vib_terms

ROOT = Path(__file__).resolve().parents[1]
TINY = ae.Architecture(d_model=32, nhead=4, num_layers=3, d_ffn=64)
TAP = 2
LABELS = pb.load_labels()


def tiny_loader(config, device=None, cache_root=None):
    torch.manual_seed(0)
    return ae.AcousticEncoder(ae.FeatureConfig(layers=(config["encoder"]["tap"],)), TINY, device="cpu")


# ---------------------------------------------------------------- notebook references

def notebook_draws(train, seeds):
    """Cell 6 of the E11-replication notebook, 1K budget."""
    by_label = defaultdict(list)
    for row in train:
        if row["split"] == "train" and row.get("preparation_status", "ok") == "ok":
            by_label[row["label"]].append(row)
    out = {}
    for seed in seeds:
        rng = random.Random(seed)
        by_dialect = [rng.sample(by_label[label], 200) for label in LABELS]
        draws = {}
        for budget in (1000, 4000):
            rows = [row for label_rows in by_dialect for row in label_rows[:budget // len(LABELS)]]
            rng.shuffle(rows)
            draws[budget] = rows
        out[seed] = draws[1000]
    return out


def notebook_mini_batches(n, seed, batch_size):
    init_seed, shuffle_seed = np.random.SeedSequence(seed).generate_state(2)
    generator = torch.Generator().manual_seed(int(shuffle_seed))
    while True:
        yield from torch.randperm(n, generator=generator).split(batch_size)


def notebook_score_arms(truth, predictions, refs, n_labels, rounds=2000):
    n_classes = n_labels + 1
    codes = {key: n_classes * truth + np.where(value < 0, n_classes - 1, value) for key, value in predictions.items()}

    def f1(coded, indexes):
        counts = np.bincount(coded[indexes], minlength=n_classes ** 2).reshape(n_classes, n_classes)
        support = counts.sum(axis=0)[refs] + counts.sum(axis=1)[refs]
        hits = 2 * counts.diagonal()[refs]
        return np.divide(hits, support, out=np.zeros_like(support, dtype=float), where=support > 0).mean()

    points = {key: f1(value, slice(None)) for key, value in codes.items()}
    samples = {key: np.empty(rounds) for key in codes}
    strata = [np.flatnonzero(truth == label) for label in refs]
    rng = np.random.default_rng(117)
    for i in range(rounds):
        ids = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in strata])
        for key, value in codes.items():
            samples[key][i] = f1(value, ids)
    return points, samples


# ---------------------------------------------------------------- unit checks

class ModelTests(unittest.TestCase):
    def test_tap_pool_equals_full_encoder_layer(self):
        waves = [torch.randn(5200) * 0.1, torch.randn(3100) * 0.1]
        full = tiny_loader({"encoder": {"tap": TAP}})
        stacked, mask, _ = full.encode(waves)
        expected = ae.masked_mean_pool(stacked[0], mask)
        pool = TapMeanPool(tiny_loader({"encoder": {"tap": TAP}}), TAP)
        with torch.no_grad():
            pooled, _ = pool(waves)
        torch.testing.assert_close(pooled, expected, atol=1e-5, rtol=0)
        self.assertEqual(len(pool.encoder.model[1].transformer.encoder.layers), TAP)
        names = {n for n, _ in pool.encoder.model.named_parameters()}
        self.assertFalse(any(f"encoder.layers.{TAP}." in n for n in names), "later layers must be dropped")

    def test_only_finetuned_arm_trains_encoder_and_heads_start_equal(self):
        waves = [torch.randn(4000) * 0.1, torch.randn(2400) * 0.1]
        heads = {}
        for finetune in (False, True):
            pool = TapMeanPool(tiny_loader({"encoder": {"tap": TAP}}), TAP)
            torch.manual_seed(5)
            head = VariationalDialectHead(32, 8, 20)
            heads[finetune] = copy.deepcopy(head.state_dict())
            model = FinetuneKLModel(pool, np.zeros(32), np.ones(32), head, finetune)
            model.train()
            ce, kl = vib_terms(model.head, model.features(waves), torch.tensor([1, 2]), torch.zeros(2, 8))
            (ce + 0.01 * kl).mean().backward()
            summary = fk.gradient_check(model)
            self.assertEqual(summary["encoder_parameters_with_nonzero_gradient"] > 0, finetune)
            self.assertEqual(pool.encoder.model.training, finetune)
            self.assertFalse(pool.encoder.normalize.training)
        for name, value in heads[False].items():
            self.assertTrue(torch.equal(value, heads[True][name]))

    def test_parameter_groups_decay_head_fully_and_encoder_matrices_only(self):
        pool = TapMeanPool(tiny_loader({"encoder": {"tap": TAP}}), TAP)
        model = FinetuneKLModel(pool, np.zeros(32), np.ones(32), VariationalDialectHead(32, 8, 20), True)
        groups = {g["name"]: g for g in model.parameter_groups(1e-3, 0.01, 1e-5, 0.01)}
        self.assertEqual(len(groups["head"]["params"]), len(list(model.head.parameters())))
        self.assertEqual(groups["head"]["weight_decay"], 0.01)
        self.assertTrue(all(p.ndim >= 2 for p in groups["encoder_weights"]["params"]))
        self.assertTrue(all(p.ndim < 2 for p in groups["encoder_bias_and_norm"]["params"]))
        self.assertEqual(groups["encoder_bias_and_norm"]["weight_decay"], 0.0)


class ProtocolTests(unittest.TestCase):
    def test_draws_match_e11_replication_notebook(self):
        train = [{"clip_id": f"{label}-{i}", "label": label, "split": "train"} for label in LABELS for i in range(230)]
        ours = fk.make_draws(train, LABELS, [493, 498])
        theirs = notebook_draws(train, [493, 498])
        for seed in (493, 498):
            self.assertEqual([r["clip_id"] for r in ours[seed]], [r["clip_id"] for r in theirs[seed]])
            self.assertEqual(len(ours[seed]), 1000)
            self.assertEqual({sum(r["label"] == l for r in ours[seed]) for l in LABELS}, {50})

    def test_batch_schedule_matches_notebook_generator(self):
        for batch_size in (256, 32):
            generator = notebook_mini_batches(1000, 494, batch_size)
            expected = [next(generator).tolist() for _ in range(70)]
            self.assertEqual(fk.batch_schedule(1000, 494, batch_size, 70), expected)

    def test_bootstrap_matches_notebook_score_arms(self):
        rng = np.random.default_rng(0)
        refs = pb.reference_ids(["ALG", "EGY", "JOR", "MAU", "MOR", "PAL", "UAE", "YEM"], LABELS)
        truth = rng.choice(refs, size=400)
        predictions = {(arm, s): np.where(rng.random(400) < 0.6, truth, rng.integers(-1, 20, 400))
                       for arm in ("a", "b") for s in (1, 2)}
        ours = pb.stratified_bootstrap(truth, predictions, 20, refs, 200, 117)
        theirs = notebook_score_arms(truth, predictions, refs, 20, rounds=200)
        for key in predictions:
            self.assertAlmostEqual(ours[0][key], theirs[0][key], places=12)
            np.testing.assert_allclose(ours[1][key], theirs[1][key], rtol=0, atol=1e-12)

    def test_decision_rule(self):
        settings = {"practical_threshold_pp": 2.0, "positive_seed_fraction": 0.8, "dev_cost_floor_pp": -1.0}
        c = lambda mean, low, high, pos=5: {"mean_pp": mean, "ci_low_pp": low, "ci_high_pp": high,
                                             "positive_seeds": pos, "n_seeds": 5}
        gate, dev_ok = c(6, 3, 9), c(0, -0.5, 0.5)
        self.assertEqual(pb.decide(c(3, 1, 5), gate, dev_ok, settings, True)[0], "keep_kl")
        self.assertEqual(pb.decide(c(0.5, -0.5, 1.5), gate, dev_ok, settings, True)[0], "drop_kl")
        self.assertEqual(pb.decide(c(3, 1, 5), gate, c(-2, -3, -1), settings, True)[0], "drop_kl")
        self.assertEqual(pb.decide(c(1.5, 0.2, 2.8), gate, dev_ok, settings, True)[0], "inconclusive_run_extension")
        self.assertEqual(pb.decide(c(1.5, 0.2, 2.8), gate, dev_ok, settings, False)[0], "inconclusive_drop_kl")
        self.assertEqual(pb.decide(c(3, 1, 5, pos=3), gate, dev_ok, settings, True)[0], "inconclusive_run_extension")
        self.assertEqual(pb.decide(c(3, 1, 5), c(1, -1, 3), dev_ok, settings, True)[0], "gate_failed_stop")

    def test_config_rejects_test_manifests(self):
        config = json.loads(fk.DEFAULT_CONFIG.read_text())
        config["data"]["eval_sets"]["casablanca_test"] = {"manifest": "data/manifests/casablanca_test.jsonl"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                fk.load_config(path)
        fk.load_config()  # the committed config is valid

    def test_selection_never_scores_casablanca(self):
        config = fk.load_config()
        with self.assertRaises(ValueError):
            fk.check_stage("select", "FT-0", 498, ["dev", "casablanca_validation"], 1e-5, config)
        with self.assertRaises(ValueError):
            fk.check_stage("select", "FT-KL", 498, ["dev"], 1e-5, config)
        with self.assertRaises(ValueError):
            fk.check_stage("report", "FT-KL", 498, ["dev"], 1e-5, config)
        fk.check_stage("select", "FT-0", 498, ["dev"], 1e-5, config)


# ---------------------------------------------------------------- end to end

def write_clip(path, label_index, seconds, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000
    wave = 0.3 * np.sin(2 * np.pi * (180 + 90 * label_index) * t) + 0.02 * rng.standard_normal(len(t))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.astype(np.float32), 16000, subtype="PCM_16")
    blob = path.read_bytes()
    return {"audio_sha256": hashlib.sha256(blob).hexdigest(), "encoded_bytes": len(blob)}


def make_split(root, split, labels, per_label, start_seed):
    rows = []
    for li, label in enumerate(LABELS):
        if label not in labels:
            continue
        for k in range(per_label):
            clip_id = f"{split}-{label}-{k}"
            seconds = 0.25 + 0.05 * ((k + li) % 5)
            info = write_clip(root / "audio" / split / f"{clip_id}.wav", li, seconds, start_seed + 100 * li + k)
            rows.append({"clip_id": clip_id, "label": label, "split": "train" if split == "train" else "dev",
                         "audio_path": f"{split}/{clip_id}.wav", "duration_sec": seconds, **info})
    return rows


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        cas_labels = ["ALG", "EGY", "JOR", "MAU", "MOR", "PAL", "UAE", "YEM"]
        train = make_split(root, "train", LABELS, 4, 1)
        dev = make_split(root, "dev", LABELS, 1, 7)
        cas = make_split(root, "cas", cas_labels, 1, 9)
        cas.append({**cas[0], "clip_id": "cas-broken", "preparation_status": "audio_error"})
        config = json.loads(fk.DEFAULT_CONFIG.read_text())
        config["encoder"]["tap"] = TAP
        config["head"]["latent_dim"] = 8
        config["optimization"].update(updates=4, batch_size=8, checkpoint_every=2, log_every=1)
        config["reference"].update(updates=4, batch_size=16)
        config["encoder_lr_grid"] = [1e-4, 1e-3]
        config["data"]["train_manifest"] = str(root / "train.jsonl")
        config["data"]["train_manifest_sha256"] = write_manifest(root / "train.jsonl", train)
        config["data"]["draw"].update(per_label_pool=4, budget=40)
        config["data"]["audio_roots"] = {"adi20": "audio", "casablanca": "audio"}
        sets = config["data"]["eval_sets"]
        sets["dev"].update(manifest=str(root / "dev.jsonl"), sha256=write_manifest(root / "dev.jsonl", dev),
                           clips=len(dev))
        sets["casablanca_validation"].update(manifest=str(root / "cas.jsonl"),
                                             sha256=write_manifest(root / "cas.jsonl", cas), clips=len(cas))
        config["seeds"] = {"selection": 7, "report": [1, 2], "extension": [3]}
        config["analysis"]["bootstrap_rounds"] = 50
        cls.config_path = root / "config.json"
        cls.config_path.write_text(json.dumps(config))
        cls.config = config
        cls.patches = [patch.object(fk, "ENCODER_LOADER", tiny_loader),
                       patch.object(fk, "EXPECTED_CHECKPOINT_FILES", {})]
        for p in cls.patches:
            p.start()
        cls.common = ["--config", str(cls.config_path), "--draws-dir", str(root / "draws"),
                      "--data-root", str(root), "--runs-root", str(root / "runs"), "--device", "cpu"]
        assert fk.main(["draws", "--config", str(cls.config_path), "--draws-dir", str(root / "draws")]) == 0
        assert fk.main(["features", *cls.common]) == 0

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def test_preflight_measures_and_checks_cache(self):
        self.assertEqual(fk.main(["preflight", *self.common, "--timing-clips", "3", "--cache-check-clips", "4"]), 0)
        report = json.loads((self.root / "runs/preflight/preflight.json").read_text())
        checks = {c["check"]: c for c in report["checks"]}
        self.assertTrue(report["passed"])
        self.assertEqual(checks["cached_vs_live_features"]["status"], "ok")
        self.assertLessEqual(checks["cached_vs_live_features"]["max_abs_difference"], 1e-6)
        self.assertIn("estimated_training_hours_per_run", checks["typical_training_steps"])

    def test_smoke_runs_every_path_and_overfit_gate(self):
        self.assertEqual(fk.main(["smoke", *self.common, "--updates", "3"]), 0)
        report = json.loads(next((self.root / "runs/smoke").glob("*/smoke.json")).read_text())
        self.assertEqual(set(report["arms"]), {"FRZ-0", "FRZ-KL", "REF-L20-KL", "FT-KL"})
        self.assertTrue(report["overfit_gate"]["passed"])
        self.assertLessEqual(report["reload_max_abs_logit_difference"], 1e-4)

    def test_full_pipeline(self):
        root, common = self.root, self.common
        self.assertEqual(fk.main(["features", *common]), 0)  # a second call reuses the cache
        for lr in ("0.0001", "0.001"):
            self.assertEqual(fk.main(["train", *common, "--arm", "FT-0", "--seed", "7", "--stage", "select",
                                      "--encoder-lr", lr, "--eval", "dev"]), 0)
        self.assertEqual(fk.main(["choose-lr", "--config", str(self.config_path), "--runs-root", str(root / "runs"),
                                  "--results-dir", str(root / "results")]), 0)
        selection = root / "runs/selection.json"
        self.assertIn(json.loads(selection.read_text())["encoder_lr"], [1e-4, 1e-3])
        with self.assertRaises(ValueError):  # report runs must take the LR from selection.json
            fk.main(["train", *common, "--arm", "FT-KL", "--seed", "1", "--stage", "report", "--encoder-lr", "0.001"])
        for seed in ("1", "2"):
            for arm in ("FRZ-0", "FRZ-KL", "REF-L20-0", "REF-L20-KL", "FT-0", "FT-KL"):
                extra = ["--selection", str(selection)] if arm.startswith("FT") else []
                self.assertEqual(fk.main(["train", *common, "--arm", arm, "--seed", seed, "--stage", "report",
                                          *extra]), 0)
        run = root / "runs/report/FT-KL_seed1"
        record = json.loads((run / "run_record.json").read_text())
        self.assertEqual(record["status"], "completed")
        self.assertNotEqual(record["encoder_parameters_before"], record["encoder_parameters_after"])
        self.assertFalse((run / "resume.pt").exists())
        casablanca = pb.read_jsonl(run / "predictions_casablanca_validation.jsonl")
        self.assertEqual(casablanca[-1]["status"], "audio_error")  # failures stay in the denominator
        self.assertEqual(len(casablanca), 9)
        frozen = json.loads((root / "runs/report/FRZ-KL_seed1/run_record.json").read_text())
        self.assertEqual(frozen["train_clip_digest"], record["train_clip_digest"])
        payload = pb.analyze(root / "runs", self.config, root / "results")
        self.assertIn(payload["decision"], {"keep_kl", "drop_kl", "gate_failed_stop", "inconclusive_run_extension"})
        self.assertIn("reference_kl_gain", payload["contrasts"]["casablanca_validation"])
        for name in ("metrics_per_seed.csv", "paired_deltas.csv", "contrast_summary.csv", "summary.md"):
            self.assertTrue((root / "results" / name).exists())
        # Reload a fine-tuned model without fitting: logits match the saved predictions.
        out = root / "predict-check"
        self.assertEqual(fk.main(["predict", *common, "--model", str(run / "model.pt"), "--eval", "dev",
                                  "--output-dir", str(out)]), 0)
        saved = pb.read_jsonl(run / "predictions_dev.jsonl")
        again = pb.read_jsonl(out / "predictions_dev.jsonl")
        gap = max(np.abs(np.array(a["logits"]) - np.array(b["logits"])).max() for a, b in zip(saved, again))
        self.assertLess(gap, 1e-5)

    def test_cached_features_equal_live_pretrained_forward(self):
        rows = fk.load_draw(self.root / "draws", 1)[:6]
        pool = fk.build_pool(self.config, "cpu", None)
        path = self.root / "check" / "x.npz"
        x, ok = fk.extract_features(pool, rows, self.root / "audio", "check", path)
        live = TapMeanPool(tiny_loader(self.config), TAP)
        with torch.no_grad():
            for i, row in enumerate(rows):
                pooled, _ = live([fk.load_wave(row, self.root / "audio", live.encoder.config)])
                np.testing.assert_allclose(pooled.numpy()[0], x[i], atol=1e-6, rtol=0)

    def test_interrupted_finetuning_resumes_exactly(self):
        rows = fk.load_draw(self.root / "draws", 2)
        root = self.root / "audio"
        config = self.config

        def fresh():
            pool = TapMeanPool(tiny_loader(config), TAP)
            torch.manual_seed(2)
            model = FinetuneKLModel(pool, np.zeros(32), np.ones(32), VariationalDialectHead(32, 8, 20), True)
            waves = [fk.load_wave(r, root, pool.encoder.config) for r in rows]
            y = torch.tensor([LABELS.index(r["label"]) for r in rows])
            return model, waves, y

        identity = {"test": 1}
        fk.seed_everything(2)
        model, waves, y = fresh()
        with tempfile.TemporaryDirectory() as a:
            fk.fit_finetuned(model, waves, y, 2, 0.01, 1e-3, config, a, identity=identity)
            expected = copy.deepcopy(model.trainable_state())
        original, calls = torch.optim.AdamW.step, [0]

        def flaky(self, *args, **kwargs):
            calls[0] += 1
            if calls[0] == 3:
                raise KeyboardInterrupt
            return original(self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as b:
            fk.seed_everything(2)
            model, waves, y = fresh()
            with patch.object(torch.optim.AdamW, "step", flaky), self.assertRaises(KeyboardInterrupt):
                fk.fit_finetuned(model, waves, y, 2, 0.01, 1e-3, config, b, identity=identity)
            self.assertEqual(torch.load(Path(b) / "resume.pt", weights_only=True)["update"], 2)
            model, waves, y = fresh()
            fk.fit_finetuned(model, waves, y, 2, 0.01, 1e-3, config, b, resume=True, identity=identity)
            resumed = model.trainable_state()
        for part in ("head", "encoder"):
            for name, value in expected[part].items():
                torch.testing.assert_close(resumed[part][name], value, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()

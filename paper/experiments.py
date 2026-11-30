"""Multi-seed experiments for the arXiv version of the sim-to-real CV study.

One run = one seed. Each run trains a source-only ResNet1D-18 on the simulated
set (same recipe as scripts/retrain_and_eval.py), then evaluates it and every
adaptation method on the 22 real CVs. Nothing is selected using real labels:
adaptation methods report their final epoch.

Usage (PYTHONHASHSEED must be fixed: CVDataset seeds its augmentation RNG with
``hash(split)``):

    set PYTHONHASHSEED=0
    python paper/experiments.py --seeds 0 1 2 3 4 5 6 7 8 9
    python paper/experiments.py --seeds 0 --only source stress   # partial

Writes one JSON per seed to paper/results/seed{N}.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.cv_dataset import CVDataset, create_cv_dataloaders
from src.data.cv_features import extract_features_batch
from src.models.adda import ADDA, adda_adapt
from src.models.baseline_ml import BaselineClassifier
from src.models.dann import DANN, schedule_lambda
from src.models.few_shot import few_shot_finetune
from src.models.registry import get_model
import src.models.resnet1d  # noqa: F401  (registers resnet1d_18)

# src/data/cv_features.py calls np.trapz, removed in NumPy 2.0 (renamed np.trapezoid).
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIM_DIR = REPO_ROOT / "data" / "simulated"
SIM_PATH = SIM_DIR / "simulated_cvs.npz"
REAL_PATH = REPO_ROOT / "data" / "real" / "processed" / "real_cvs.npz"
OUT_DIR = REPO_ROOT / "paper" / "results"
CKPT_DIR = OUT_DIR / "ckpt"

# Same recipe as scripts/retrain_and_eval.py (notebook Cell 30)
CNN_CONFIG = {
    "training": {
        "batch_size": 64, "epochs": 30, "lr": 1e-4, "max_lr": 1e-3,
        "weight_decay": 1e-4, "label_smoothing": 0.1, "grad_clip_norm": 1.0,
        "early_stopping_patience": 10,
    },
    "data": {
        "root": str(SIM_DIR), "num_workers": 0, "pin_memory": False,
        "augmentation": {
            "noise_sigma": 0.1, "baseline_drift": 0.05, "scale_jitter": 0.05,
            "time_shift_max": 5, "channel_dropout_prob": 0.05, "sr_shuffle_prob": 0.1,
        },
    },
}
# Same as scripts/train_dann_eval.py
DANN_CONFIG = {
    "epochs": 30, "backbone_lr": 1e-5, "disc_lr": 1e-3, "weight_decay": 1e-4,
    "domain_weight": 0.3, "grad_clip_norm": 1.0, "label_smoothing": 0.1,
}
# Notebook sim-to-real log row "ADDA (lr=1e-4, 100ep)"
ADDA_CONFIG = {"epochs": 100, "lr": 1e-4}
FEW_SHOT_SPLITS = 20


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Bit-for-bit reruns: cuDNN autotuning and AMP made two runs of the same seed differ
# by up to 9 points of real accuracy.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
USE_AMP = False


# ── Data ────────────────────────────────────────────────────────────────────

def to_tensor(signals: np.ndarray, scan_rates: np.ndarray, norm: CVDataset) -> torch.Tensor:
    """(N, 6, 500) traces + (N, 6) rates -> normalized (N, 18, 250), as CVDataset does."""
    n, n_sr, length = signals.shape
    mid = length // 2
    out = np.empty((n, n_sr * 3, mid), dtype=np.float32)
    for sr_i in range(n_sr):
        out[:, sr_i * 3] = signals[:, sr_i, :mid]
        out[:, sr_i * 3 + 1] = signals[:, sr_i, mid:]
        out[:, sr_i * 3 + 2] = scan_rates[:, sr_i:sr_i + 1]
    out = (out - norm.channel_mean[None, :, None]) / norm.channel_std[None, :, None]
    return torch.from_numpy(out.astype(np.float32))


def renorm(signals: np.ndarray) -> np.ndarray:
    """Per-sample global max-abs normalization (simulator and ingest both do this)."""
    m = np.abs(signals).reshape(len(signals), -1).max(1)
    return signals / np.where(m > 0, m, 1.0)[:, None, None]


def load_real(mechanisms: list[str]) -> dict:
    d = np.load(REAL_PATH, allow_pickle=True)
    mask = np.array([lbl in mechanisms for lbl in d["labels"]])
    idx = {m: i for i, m in enumerate(mechanisms)}
    return {
        "signals": d["signals"][mask], "scan_rates": d["scan_rates"][mask],
        "labels": d["labels"][mask], "sources": d["sources"][mask],
        "y": np.array([idx[l] for l in d["labels"][mask]]),
    }


def canonical_sign(signals: np.ndarray) -> np.ndarray:
    """Flip current sign where the first-sweep extremum is positive.

    The simulator always starts with a reductive (negative-current) sweep. An
    oxidative-first CV maps onto that under (E, i) -> (-E, -i); since the model
    never sees the potential axis, only the current sign changes.
    """
    out = signals.copy()
    for k in range(len(out)):
        fwd = out[k, 0, : out.shape[2] // 2]
        if fwd[np.argmax(np.abs(fwd))] > 0:
            out[k] = -out[k]
    return out


def stress_conditions(sig: np.ndarray, sr: np.ndarray) -> dict:
    """Apply the input-spec mismatches seen in the real set to simulated test CVs."""
    conds = {"clean": (sig, sr)}
    # Single scan rate repeated in all 6 slots (brown, sandford, sheng fig4c)
    for k, name in [(0, "single_rate_0.1"), (5, "single_rate_1.0")]:
        conds[name] = (renorm(np.repeat(sig[:, k:k + 1], 6, 1)), np.repeat(sr[:, k:k + 1], 6, 1))
    # Two rates: slot 0 + slot 5 repeated (hoar fig1 pattern)
    conds["two_rates"] = (renorm(np.concatenate([sig[:, :1], np.repeat(sig[:, 5:6], 5, 1)], 1)),
                          np.concatenate([sr[:, :1], np.repeat(sr[:, 5:6], 5, 1)], 1))
    conds["sign_flip"] = (-sig, sr)
    conds["time_reversed"] = (sig[:, :, ::-1].copy(), sr)
    # Scan-rate channel out of the 0.1-1 V/s training range, curves unchanged
    conds["rate_label_x0.1"] = (sig, sr * 0.1)
    conds["rate_label_x2"] = (sig, sr * 2.0)
    # Coarse digitization: ~32 points per trace, 2-decimal rounding, linear re-interpolation
    n_pts, L = 32, sig.shape[2]
    t_full, t_coarse = np.arange(L), np.linspace(0, L - 1, n_pts)
    dig = np.empty_like(sig)
    for i in range(sig.shape[0]):
        for j in range(sig.shape[1]):
            pts = np.round(np.interp(t_coarse, t_full, sig[i, j]), 2)
            dig[i, j] = np.interp(t_full, t_coarse, pts)
    conds["digitized_32pt"] = (renorm(dig), sr)
    return conds


# ── Models ──────────────────────────────────────────────────────────────────

def new_model(n_classes: int) -> nn.Module:
    return get_model("resnet1d_18", in_channels=18, num_classes=n_classes,
                     zero_init_residual=True).to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(X[i:i + batch].to(DEVICE)), -1).cpu() for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_source(seed: int, n_classes: int, train_dl, val_dl) -> tuple[nn.Module, dict]:
    """Source-only training, same loop as scripts/retrain_and_eval.run_training (no mixup)."""
    tcfg = CNN_CONFIG["training"]
    set_seed(seed)
    model = new_model(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=tcfg["max_lr"], epochs=tcfg["epochs"], steps_per_epoch=len(train_dl),
        pct_start=0.1, anneal_strategy="cos", div_factor=tcfg["max_lr"] / tcfg["lr"],
        final_div_factor=1e4)
    crit = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])
    use_amp = USE_AMP and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    best_acc, best_state, stale, hist = -1.0, None, 0, {"train_loss": [], "val_acc": []}

    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast(DEVICE.type, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        val_acc = eval_loader(model, val_dl)
        hist["train_loss"].append(tot / n)
        hist["val_acc"].append(val_acc)
        if val_acc > best_acc:
            best_acc, best_state, stale = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= tcfg["early_stopping_patience"]:
            break
    model.load_state_dict(best_state)
    hist["best_val_acc"] = best_acc
    return model, hist


@torch.no_grad()
def eval_loader(model: nn.Module, dl) -> float:
    model.eval()
    correct = total = 0
    for x, y in dl:
        correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def run_dann(source: nn.Module, n_classes: int, train_dl, real_X: torch.Tensor, real_y: np.ndarray,
             freeze_bn: bool, seed: int) -> dict:
    """DANN fine-tune from the source model (train_dann_eval.py loop), final epoch reported.

    freeze_bn=False reproduces the original script, where target batches update
    BatchNorm running stats. freeze_bn=True keeps BN in eval mode during adaptation.
    """
    set_seed(seed)
    cfg = DANN_CONFIG
    dann = DANN(copy.deepcopy(source), feature_dim=512, num_classes=n_classes).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": dann.backbone.parameters(), "lr": cfg["backbone_lr"]},
        {"params": dann.discriminator.parameters(), "lr": cfg["disc_lr"]},
    ], weight_decay=cfg["weight_decay"])
    cls_crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    dom_crit = nn.BCEWithLogitsLoss()
    real_dev = real_X.to(DEVICE)
    per_epoch_real = []

    for epoch in range(1, cfg["epochs"] + 1):
        dann.train()
        if freeze_bn:
            for m in dann.backbone.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
        lam = schedule_lambda(epoch, cfg["epochs"])
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            tgt = real_dev[torch.randint(0, len(real_dev), (len(x),))]
            opt.zero_grad()
            cls_logits, src_dom = dann(x, lambda_=lam)
            _, tgt_dom = dann(tgt, lambda_=lam)
            dom_loss = (dom_crit(src_dom, torch.ones_like(src_dom))
                        + dom_crit(tgt_dom, torch.zeros_like(tgt_dom))) / 2
            loss = cls_crit(cls_logits, y) + cfg["domain_weight"] * dom_loss
            loss.backward()
            nn.utils.clip_grad_norm_(dann.parameters(), cfg["grad_clip_norm"])
            opt.step()
        per_epoch_real.append(float((predict(dann.backbone, real_X).argmax(1) == real_y).mean()))
    return {"model": dann.backbone, "real_acc_per_epoch": per_epoch_real}


def run_adabn(source: nn.Module, real_X: torch.Tensor) -> nn.Module:
    """AdaBN: replace BN running stats with statistics of the real set."""
    model = copy.deepcopy(source)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None  # cumulative average
    model.train()
    with torch.no_grad():
        model(real_X.to(DEVICE))
    return model


def run_adda(source: nn.Module, n_classes: int, train_dl, real_X: torch.Tensor, seed: int) -> nn.Module:
    set_seed(seed)
    adda = ADDA(copy.deepcopy(source), feature_dim=512, num_classes=n_classes)
    adda_adapt(adda, train_dl, real_X, epochs=ADDA_CONFIG["epochs"], lr=ADDA_CONFIG["lr"],
               device=DEVICE, verbose=False)

    class _Target(nn.Module):
        def __init__(self, enc, fc):
            super().__init__()
            self.enc, self.fc = enc, fc

        def forward(self, x):
            return self.fc(self.enc.get_features(x))

    return _Target(adda.target_encoder, adda.classifier).to(DEVICE)


def run_few_shot(source: nn.Module, real_X: torch.Tensor, real_y: np.ndarray, n_classes: int,
                 seed: int) -> list[dict]:
    """1 labeled real CV per class, FC head only; 20 random splits per seed."""
    out = []
    for split in range(FEW_SHOT_SPLITS):
        split_seed = seed * 1000 + split
        torch.manual_seed(split_seed)
        _, res = few_shot_finetune(source, real_X, real_y, n_per_class=1, num_classes=n_classes,
                                   seed=split_seed, device=DEVICE)
        out.append({"split_seed": split_seed, "test_acc": res["test_acc"], "n_test": res["n_test"]})
    return out


# ── Main ────────────────────────────────────────────────────────────────────

ALL_PARTS = ["source", "stress", "canonical", "adabn", "dann", "dann_bnfrozen", "adda",
             "few_shot", "classical"]


def run_seed(seed: int, parts: list[str]) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"seed{seed}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"seed": seed}

    def save() -> None:  # after every part, so a crash keeps finished work
        out_path.write_text(json.dumps(res))

    sim = np.load(SIM_PATH)
    mechanisms = sorted(set(sim["labels"].tolist()))
    n_classes = len(mechanisms)
    set_seed(seed)
    train_dl, val_dl, test_dl = create_cv_dataloaders(CNN_CONFIG)
    norm = train_dl.dataset
    real = load_real(mechanisms)
    real_X = to_tensor(real["signals"], real["scan_rates"], norm)
    real_y = real["y"]
    res.update({"mechanisms": mechanisms, "real_sources": real["sources"].tolist(),
                "real_labels": real["labels"].tolist()})

    ckpt = CKPT_DIR / f"source_seed{seed}.pt"
    source = new_model(n_classes)
    if ckpt.exists() and "source" not in parts:
        source.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    else:
        source, hist = train_source(seed, n_classes, train_dl, val_dl)
        torch.save(source.state_dict(), ckpt)
        res["source_history"] = hist

    def record(name: str, model: nn.Module, extra: dict | None = None) -> None:
        probs = predict(model, real_X)
        entry = {"sim_test_acc": eval_loader(model, test_dl),
                 "real_pred": probs.argmax(1).tolist(), "real_probs": probs.round(4).tolist(),
                 "real_acc": float((probs.argmax(1) == real_y).mean())}
        entry.update(extra or {})
        res.setdefault("methods", {})[name] = entry
        save()
        print(f"  seed {seed} {name:16s} sim={entry['sim_test_acc']:.4f} real={entry['real_acc']:.4f}",
              flush=True)

    if "source" in parts or "methods" not in res or "source_only" not in res.get("methods", {}):
        record("source_only", source)

    if "stress" in parts:
        test_idx = test_dl.dataset._indices
        conds = stress_conditions(sim["signals"][test_idx], sim["scan_rates"][test_idx])
        y_test = test_dl.dataset._labels[test_idx]
        res["stress"] = {name: float((predict(source, to_tensor(s, r, norm)).argmax(1) == y_test).mean())
                         for name, (s, r) in conds.items()}
        print(f"  seed {seed} stress {res['stress']}", flush=True)
        save()

    if "canonical" in parts:
        X = to_tensor(canonical_sign(real["signals"]), real["scan_rates"], norm)
        probs = predict(source, X)
        res.setdefault("methods", {})["source_canonical_sign"] = {
            "real_pred": probs.argmax(1).tolist(), "real_probs": probs.round(4).tolist(),
            "real_acc": float((probs.argmax(1) == real_y).mean())}
        print(f"  seed {seed} canonical_sign real={res['methods']['source_canonical_sign']['real_acc']:.4f}")
        save()

    if "adabn" in parts:
        record("adabn", run_adabn(source, real_X))

    for name, frozen in [("dann", False), ("dann_bnfrozen", True)]:
        if name in parts:
            r = run_dann(source, n_classes, train_dl, real_X, real_y, freeze_bn=frozen, seed=seed)
            record(name, r["model"], {"real_acc_per_epoch": r["real_acc_per_epoch"]})

    if "adda" in parts:
        record("adda", run_adda(source, n_classes, train_dl, real_X, seed))

    if "few_shot" in parts:
        res["few_shot_1pc"] = run_few_shot(source, real_X, real_y, n_classes, seed)
        accs = [s["test_acc"] for s in res["few_shot_1pc"]]
        print(f"  seed {seed} few_shot mean={np.mean(accs):.4f}", flush=True)
        save()

    if "classical" in parts:
        tr_idx, te_idx = train_dl.dataset._indices, test_dl.dataset._indices
        labels = train_dl.dataset._labels
        feat_cache = CKPT_DIR / "sim_features.npy"  # seed-independent
        if feat_cache.exists():
            F_all = np.load(feat_cache)
        else:
            F_all = extract_features_batch(sim["signals"], sim["scan_rates"])
            np.save(feat_cache, F_all)
        F_real = extract_features_batch(real["signals"], real["scan_rates"])
        for method in ["random_forest", "logistic", "xgboost"]:
            if method == "logistic":
                # BaselineClassifier passes multi_class=, removed in scikit-learn >= 1.7;
                # multinomial is now the default, so the model is otherwise identical.
                from sklearn.linear_model import LogisticRegression
                clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
                clf.fit(np.nan_to_num(F_all[tr_idx], nan=0.0, posinf=0.0, neginf=0.0), labels[tr_idx])
                clf.predict = (lambda f, m=clf.predict: m(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)))
            else:
                clf = BaselineClassifier(method, {"random_state": seed}).fit(F_all[tr_idx], labels[tr_idx])
            pred = clf.predict(F_real)
            res.setdefault("methods", {})[f"features_{method}"] = {
                "sim_test_acc": float((clf.predict(F_all[te_idx]) == labels[te_idx]).mean()),
                "real_pred": np.asarray(pred).tolist(),
                "real_acc": float((np.asarray(pred) == real_y).mean())}
            print(f"  seed {seed} features_{method} real={res['methods'][f'features_{method}']['real_acc']:.4f}",
                  flush=True)

    res.setdefault("timing_s", {})[",".join(parts)] = round(time.time() - t0, 1)
    save()
    print(f"seed {seed} done in {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="+", default=ALL_PARTS, choices=ALL_PARTS)
    args = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("Set PYTHONHASHSEED=0 (CVDataset seeds augmentation with hash(split)).")
    for s in args.seeds:
        run_seed(s, args.only)

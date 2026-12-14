"""Phần dùng chung cho stretch/: nạp dữ liệu, dựng kho tổng hợp sạch và quét alpha giống CP5 của run.py."""
from __future__ import annotations

import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

# Giữ đúng lưới alpha, ngưỡng bảo vệ và seed DR như `python run.py all` để số liệu so sánh được với cp5_mixing.json
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04
DR_SEED = 12
OUT_DIR = LAB / "stretch" / "results"


def split(pack):
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    return (R["emb"][~hv], R["label"][~hv]), (R["emb"][hv], R["label"][hv], R["slice_id"][hv])


def adapted_sim(pack):
    S, R = pack.sim, pack.real
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    return sim_adapt.apply_targeted_dr(csX, gs, seed=DR_SEED), csy


def curated_gen_keep(pack, min_iou: float = 0.60, min_score: float = 0.55):
    G = pack.gen
    (_, _), (X_va, _, _) = split(pack)
    tk, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    gk, dd = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    return tk, rep, gk, dd


def sweep(pack, synth_X, synth_y, sample_weight_fn=None) -> list[dict]:
    """Quét alpha cùng ngân sách (tổng trọng số = len(real_train)) và đo trên val thật theo cảnh."""
    (X_tr, y_tr), (X_va, y_va, sl_va) = split(pack)
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "night_rain_f1": sm["per_slice"]["night_rain"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    return rows


def datasets(names: list[str]) -> list[tuple[str, object]]:
    """'my' = data/my_data (theo MSHV), 'P1'/'P2' = fixture công khai."""
    out = []
    for n in names:
        path = LAB / "data" / "my_data" if n == "my" else LAB / "tests" / "fixtures" / n
        out.append((n, load_pack(path)))
    return out

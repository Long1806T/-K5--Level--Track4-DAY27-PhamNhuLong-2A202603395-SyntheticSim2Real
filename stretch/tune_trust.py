"""ST1 · Tự chọn ngưỡng Label Trust (min_iou, min_score) từ tập 60 mẫu kiểm tay.

Quy tắc chọn:
    1. Quét lưới min_iou, min_score trong [0.05, 0.95], bước 0.05 (max_ghosts giữ 0).
    2. Chỉ xét các cặp có clean_precision_kept >= 0.98 trên tập kiểm tay (và giữ ít nhất 1 mẫu kiểm tay).
    3. "margin" của một cặp = khoảng cách nhỏ nhất từ ngưỡng tới verifier_score / IoU của các mẫu kiểm tay.
       - Quy tắc ngây thơ (naive): giữ nhiều mẫu gen_pool nhất; hoà thì margin lớn hơn.
       - Quy tắc an toàn (safe, dùng làm kết quả ST1): chỉ xét cặp có margin >= MIN_MARGIN, rồi giữ nhiều
         mẫu nhất; hoà thì margin lớn hơn. Lý do: với 60 mẫu kiểm tay, đặt ngưỡng sát một mẫu bẩn đã kiểm
         thì rất dễ để lọt các mẫu bẩn chưa kiểm nằm ngay bên kia ngưỡng (xem STRETCH.md).
Sau đó chạy lại phép quét alpha của CP5 với ngưỡng mặc định và ngưỡng đã chọn để so sánh Recall night_rain.

Chạy từ thư mục gốc lab:  python stretch/tune_trust.py [my P1 P2]
"""
from __future__ import annotations

import sys

import numpy as np

from common import OUT_DIR, MAX_DAY_DROP, adapted_sim, curated_gen_keep, datasets, sweep  # noqa: E402
from lib.io import write_json
from starter import label_trust, mixing

GRID = np.round(np.arange(0.05, 0.9501, 0.05), 2)
DEFAULT = (0.60, 0.55)
MIN_PRECISION = 0.98
MIN_MARGIN = 0.10


def audit_values(G) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    am = np.asarray(G["audit_mask"], dtype=bool)
    sc = np.asarray(G["verifier_scores"], dtype=float)[am]
    iou = label_trust.box_iou(np.asarray(G["prompt_boxes"])[am], np.asarray(G["verifier_boxes"])[am])
    return sc, iou, np.asarray(G["audit_is_clean"]).astype(int)


def separation(G) -> dict:
    """Khe hở giữa mẫu sạch và mẫu bẩn trên tập kiểm tay, theo từng đại lượng."""
    sc, iou, clean = audit_values(G)
    valid_box = label_trust.box_area(np.asarray(G["verifier_boxes"])[np.asarray(G["audit_mask"], dtype=bool)]) > 0
    dirty_score = sc[(clean == 0) & (sc < 0.5)]          # mẫu thiếu vật: score thấp
    dirty_iou = iou[(clean == 0) & valid_box & (sc >= 0.5)]  # mẫu lệch hộp hoặc vật ma: score cao
    return {
        "clean_score_min": float(sc[clean == 1].min()),
        "dirty_low_score_max": float(dirty_score.max()) if len(dirty_score) else None,
        "clean_iou_min": float(iou[clean == 1].min()),
        "dirty_iou_values": sorted(round(float(v), 3) for v in dirty_iou),
    }


def tune(G) -> tuple[dict, list[dict]]:
    sc, iou, _ = audit_values(G)
    iou_pos = iou[iou > 0]
    table = []
    for mi in GRID:
        for ms in GRID:
            keep, rep = label_trust.filter_label_trust(G, min_iou=float(mi), min_score=float(ms))
            aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            table.append({
                "min_iou": float(mi), "min_score": float(ms), "kept": rep["kept"],
                "kept_in_audit": aq["kept_in_audit"],
                "clean_precision_kept": aq["clean_precision_kept"],
                "dirty_rejection_recall": aq["dirty_rejection_recall"],
                "margin": float(min(np.min(np.abs(sc - ms)), np.min(np.abs(iou_pos - mi)) if len(iou_pos) else 1.0)),
            })
    ok = [r for r in table if r["kept_in_audit"] > 0 and r["clean_precision_kept"] >= MIN_PRECISION]
    if not ok:
        raise RuntimeError("Không có cặp ngưỡng nào đạt clean_precision_kept >= 0.98")

    def key(r):
        return (r["kept"], round(r["margin"], 6), r["min_iou"] + r["min_score"])

    naive = max(ok, key=key)
    safe_pool = [r for r in ok if r["margin"] >= MIN_MARGIN] or ok
    return {"naive": naive, "safe": max(safe_pool, key=key)}, table


def low_iou_kept(G, min_iou, min_score) -> int:
    """Số mẫu được giữ có IoU prompt/verifier < 0.6 (dấu hiệu lệch hộp; mẫu sạch trên cả 3 gói đều có IoU >= 0.69)."""
    keep, _ = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    iou = label_trust.box_iou(G["prompt_boxes"], G["verifier_boxes"])
    return int(np.sum(keep & (iou < 0.6)))


def cp5_eval(pack, min_iou, min_score, sim_X, sim_y) -> dict:
    tk, rep, gk, dd = curated_gen_keep(pack, min_iou, min_score)
    G = pack.gen
    cur_X = np.vstack([G["emb"][gk], sim_X])
    cur_y = np.concatenate([G["label"][gk], sim_y])
    rows = sweep(pack, cur_X, cur_y)
    sel = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    return {
        "min_iou": min_iou, "min_score": min_score,
        "after_label_trust": rep["kept"], "after_dedup_decontam": dd["kept_final"],
        "sweep": rows, "selection": sel,
    }


def main(names: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, pack in datasets(names):
        choice, table = tune(pack.gen)
        sim_X, sim_y = adapted_sim(pack)
        default_row = next(r for r in table if r["min_iou"] == DEFAULT[0] and r["min_score"] == DEFAULT[1])
        rows = {"default": default_row, "naive": choice["naive"], "safe": choice["safe"]}
        entry = {
            "grid_size": len(table),
            "grid_feasible": sum(1 for r in table if r["kept_in_audit"] > 0 and r["clean_precision_kept"] >= MIN_PRECISION),
            "audit_separation": separation(pack.gen),
            "grid": table,
        }
        print(f"[{name}] lưới {entry['grid_size']} cặp, {entry['grid_feasible']} cặp đạt precision >= {MIN_PRECISION}")
        print(f"  khe hở kiểm tay: {entry['audit_separation']}")
        for tag, r in rows.items():
            ev = cp5_eval(pack, r["min_iou"], r["min_score"], sim_X, sim_y)
            sel = ev["selection"]
            entry[tag] = {**r, "low_iou_kept": low_iou_kept(pack.gen, r["min_iou"], r["min_score"]), "cp5": ev}
            print(f"  {tag:7s} ({r['min_iou']:.2f}, {r['min_score']:.2f}) margin={r['margin']:.3f}: giữ {r['kept']} "
                  f"(IoU<0.6: {entry[tag]['low_iou_kept']}) -> sau dedup {ev['after_dedup_decontam']}, alpha*={sel['selected_alpha']}, "
                  f"NR recall={sel['selected_night_rain_recall']:.3f}, DC F1={sel['selected_day_clear_f1']:.3f}")
        entry["night_rain_recall_delta_safe_vs_default"] = (
            entry["safe"]["cp5"]["selection"]["selected_night_rain_recall"]
            - entry["default"]["cp5"]["selection"]["selected_night_rain_recall"])
        report[name] = entry
    write_json(OUT_DIR / "st1_tune_trust.json", report)
    print(f"Đã ghi {OUT_DIR / 'st1_tune_trust.json'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["my", "P1", "P2"])

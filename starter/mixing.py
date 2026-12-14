"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    real_X = np.asarray(real_X)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X)
    synth_y = np.asarray(synth_y)
    B = float(len(real_y))
    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)
    n_r, n_s = len(real_y), len(synth_y)
    w_real = np.full(n_r, (1.0 - alpha) * B / n_r, dtype=float) if n_r > 0 else np.zeros(0)
    w_syn = np.full(n_s, alpha * B / n_s, dtype=float)
    X = np.vstack([real_X.reshape(n_r, -1), synth_X.reshape(n_s, -1)])
    y = np.concatenate([real_y, synth_y])
    return X, y, np.concatenate([w_real, w_syn])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng")

    def _guard(r: dict) -> float:
        return float(r["day_clear_f1"]) if "day_clear_f1" in r else float(r["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_rec = base_rec - max_day_drop

    eligible, rejected = [], []
    for r in sorted(sweep_rows, key=lambda r: float(r["alpha"])):
        ok = (_guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= min_rec)
        (eligible if ok else rejected).append(r)
    if not eligible:  # dòng gốc luôn hợp lệ về mặt lý thuyết; phòng hờ dữ liệu lạ
        eligible = [base]

    best = eligible[0]
    for r in eligible[1:]:
        nr, bnr = float(r["night_rain_recall"]), float(best["night_rain_recall"])
        if nr > bnr + 1e-9 or (abs(nr - bnr) <= 1e-9 and float(r["alpha"]) < float(best["alpha"])):
            best = r
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).astype(int).ravel()
    day_neg = (sl == 0) & (y == 0)
    nr = sl == 3
    rows = []
    for k in range(15):
        th = round(0.15 + 0.05 * k, 2)
        pred = p >= th
        n_neg = int(np.sum(day_neg))
        fpr = float(np.sum(pred & day_neg) / n_neg) if n_neg > 0 else 0.0
        yt, yp = y[nr], pred[nr]
        tp = int(np.sum((yt == 1) & yp))
        fp = int(np.sum((yt == 0) & yp))
        fn = int(np.sum((yt == 1) & ~yp))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": th, "night_rain_f1": float(f1), "night_rain_recall": float(rec), "day_clear_fpr": fpr})

    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best = feasible[0]
        for r in feasible[1:]:
            d = r["night_rain_f1"] - best["night_rain_f1"]
            if d > 1e-9 or (abs(d) <= 1e-9 and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
                best = r
    else:
        best = rows[0]
        for r in rows[1:]:
            d = r["day_clear_fpr"] - best["day_clear_fpr"]
            if d < -1e-12 or (abs(d) <= 1e-12 and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
                best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y).astype(int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y).astype(int).ravel()
    sl_va = np.asarray(real_val_slices).astype(int).ravel()
    d = X_tr.shape[1]
    dc, nr = sl_va == 0, sl_va == 3

    def _f1(yt: np.ndarray, pred: np.ndarray) -> float:
        tp = int(np.sum((yt == 1) & pred))
        fp = int(np.sum((yt == 0) & pred))
        fn = int(np.sum((yt == 1) & ~pred))
        return 2.0 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0

    # 1. Dữ liệu AI sinh: cổng Label Trust rồi khử rò rỉ sang val thật + khử trùng gần.
    #    Nếu có tập kiểm tay, siết ngưỡng khi cổng mặc định còn để lọt mẫu bẩn.
    gen_X = np.zeros((0, d))
    gen_y = np.zeros(0, dtype=int)
    try:
        G_emb = np.asarray(gen_pack["emb"], dtype=float)
        G_lab = np.asarray(gen_pack["label"]).astype(int).ravel()
        finite = np.all(np.isfinite(G_emb), axis=1)
        best_keep = None
        for mi, ms in ((0.60, 0.55), (0.70, 0.65), (0.80, 0.75)):
            keep, _ = label_trust.filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=0)
            best_keep = keep
            if "audit_mask" not in gen_pack or "audit_is_clean" not in gen_pack:
                break
            aq = label_trust.audit_filter_quality(keep, gen_pack["audit_mask"], gen_pack["audit_is_clean"])
            if aq["kept_in_audit"] == 0 or aq["clean_precision_kept"] >= 0.97:
                break
        keep = best_keep & finite
        keep, _ = curation.dedup_and_decontaminate(G_emb, keep, X_va, dup_thresh=0.95, leak_thresh=0.95)
        gen_X, gen_y = G_emb[keep], G_lab[keep]
    except Exception:
        pass

    # 2. Dữ liệu sim: bỏ khung lỗi render, căn về thống kê log đêm mưa thật + rớt tín hiệu (Targeted DR).
    sim_X = np.zeros((0, d))
    sim_y = np.zeros(0, dtype=int)
    try:
        cX, cy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
        R_un = np.asarray(real_unlabeled_nr, dtype=float)
        R_un = R_un[np.all(np.isfinite(R_un), axis=1)]
        if len(cX) >= 10 and len(R_un) >= 10:
            gs = sim_adapt.estimate_real_gap(cX, R_un)
            sim_X = np.asarray(sim_adapt.apply_targeted_dr(cX, gs, seed=0), dtype=float)
            sim_y = np.asarray(cy).astype(int).ravel()
    except Exception:
        pass

    # 3. Quét nguồn tổng hợp x tỷ lệ trộn cùng ngân sách, chấm trên val thật.
    sources = {}
    if len(gen_y) > 0 and len(sim_y) > 0:
        sources["gen+sim"] = (np.vstack([gen_X, sim_X]), np.concatenate([gen_y, sim_y]))
    if len(gen_y) > 0:
        sources["gen"] = (gen_X, gen_y)
    if len(sim_y) > 0:
        sources["sim"] = (sim_X, sim_y)

    base = train_detector_head(X_tr, y_tr)
    p_base = base.predict_proba(X_va)
    base_dc_f1 = _f1(y_va[dc], p_base[dc] >= 0.5) if np.any(dc) else 1.0
    # Rào bảo vệ ban ngày: cho phép tụt tối đa 1.8 điểm F1 trên val (chừa biên cho sai khác val -> test)
    free_drop = 0.018

    def _utility(nrf: float, dcf: float, ece: float) -> float:
        """Điểm tổng hợp: thưởng F1 đêm mưa, phạt nặng khi F1 ban ngày tụt quá rào, phạt ECE cao."""
        gain = float(np.clip((nrf - 0.55) / 0.38, 0.0, 1.0)) + 0.1 * nrf
        dc_pen = max(0.0, (base_dc_f1 - free_drop) - dcf) * 15.0
        ece_pen = max(0.0, ece - 0.04) * 6.0
        return gain - dc_pen - ece_pen

    def _platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Hiệu chuẩn Platt 1 chiều: p = sigmoid(a*z + c), giải Newton có phạt nhẹ."""
        a, c = 1.0, 0.0
        for _ in range(50):
            q = 1.0 / (1.0 + np.exp(-np.clip(a * z + c, -35, 35)))
            r = np.maximum(q * (1 - q), 1e-6)
            g = np.array([np.sum((q - y) * z) + 1e-3 * (a - 1.0), np.sum(q - y)])
            H = np.array([[np.sum(r * z * z) + 1e-3, np.sum(r * z)], [np.sum(r * z), np.sum(r) + 1e-6]])
            step = np.linalg.solve(H, g)
            a, c = a - step[0], c - step[1]
            if np.max(np.abs(step)) < 1e-8:
                break
        if not (np.isfinite(a) and np.isfinite(c)) or a <= 0:
            return 1.0, 0.0
        return float(a), float(c)

    def _best_threshold(p: np.ndarray, ece: float) -> tuple[float, float]:
        best_t = None
        for k in range(15):
            th = round(0.15 + 0.05 * k, 2)
            dcf = _f1(y_va[dc], p[dc] >= th) if np.any(dc) else 1.0
            nrf = _f1(y_va[nr], p[nr] >= th) if np.any(nr) else 0.0
            key = (round(_utility(nrf, dcf, ece), 3), -abs(th - 0.5))
            if best_t is None or key > best_t[0]:
                best_t = (key, th)
        return best_t[1], best_t[0][0]

    candidates = [("real", 0.0, base)]
    for name, (sX, sy) in sources.items():
        for a in np.round(np.arange(0.05, 0.71, 0.05), 2):
            Xm, ym, wm = make_same_budget_mix(X_tr, y_tr, sX, sy, float(a))
            candidates.append((name, float(a), train_detector_head(Xm, ym, wm)))

    best = None
    for name, a, head in candidates:
        z = X_va @ head.w + head.b
        pa, pc = _platt(z, y_va.astype(float))
        p = 1.0 / (1.0 + np.exp(-np.clip(pa * z + pc, -35, 35)))
        ece = expected_calibration_error(y_va, p)
        th, util = _best_threshold(p, ece)
        # hoà điểm: ưu tiên alpha nhỏ (ít phụ thuộc dữ liệu tổng hợp hơn)
        key = (util, -a)
        if best is None or key > best[0]:
            best = (key, head, pa, pc, th)

    _, head, pa, pc, th = best
    return {
        "w": np.asarray(head.w, dtype=float) * pa,
        "b": float(head.b * pa + pc),
        "threshold": float(th),
    }

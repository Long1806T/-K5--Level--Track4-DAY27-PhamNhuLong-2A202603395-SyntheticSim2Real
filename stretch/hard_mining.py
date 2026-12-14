"""ST2 · Hard-Example Curation: giữ 50 % mẫu tổng hợp gần biên quyết định nhất của det-v1.

Quy trình (mỗi gói dữ liệu):
    1. Kho tổng hợp sạch = gen_pool qua Label Trust + khử rò rỉ/trùng  ∪  sim_pool qua sanitize + Targeted DR
       (giống hệt CP5 của `python run.py all`).
    2. det-v1 = head huấn luyện chỉ trên real train; độ khó của mẫu i: |p_i - 0.5| (càng nhỏ càng khó).
    3. hard-mining 50 %: giữ k = floor(N/2) mẫu có |p - 0.5| nhỏ nhất (hoà thì chỉ số nhỏ trước).
       random 50 %: giữ k mẫu ngẫu nhiên, lặp N_RANDOM seed và lấy trung bình ± độ lệch chuẩn.
    4. Quét alpha cùng ngân sách (tổng trọng số = len(real_train)) cho cả hai, chọn alpha* bằng
       `select_mix_ratio(max_day_drop=0.04)` và vẽ đường cong.

Chạy từ thư mục gốc lab:  python stretch/hard_mining.py [my P1 P2]
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import ALPHAS, MAX_DAY_DROP, OUT_DIR, adapted_sim, curated_gen_keep, datasets, split, sweep  # noqa: E402
from lib.io import write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import mixing  # noqa: E402

N_RANDOM = 10
KEEP_FRAC = 0.5
METRICS = ("night_rain_recall", "night_rain_f1", "day_clear_f1", "day_clear_recall")


def hard_mask(probs: np.ndarray, k: int) -> np.ndarray:
    order = np.lexsort((np.arange(len(probs)), np.abs(probs - 0.5)))
    m = np.zeros(len(probs), dtype=bool)
    m[order[:k]] = True
    return m


def summarize(rows: list[dict]) -> dict:
    sel = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    return {"sweep": rows, "selection": sel}


def run_one(name, pack) -> dict:
    (X_tr, y_tr), _ = split(pack)
    G = pack.gen
    _, _, gk, _ = curated_gen_keep(pack)
    sim_X, sim_y = adapted_sim(pack)
    cur_X = np.vstack([G["emb"][gk], sim_X])
    cur_y = np.concatenate([G["label"][gk], sim_y])
    src = np.array(["gen"] * int(np.sum(gk)) + ["sim"] * len(sim_y))
    n = len(cur_y)
    k = int(np.floor(n * KEEP_FRAC))

    v1 = train_detector_head(X_tr, y_tr)
    p = v1.predict_proba(cur_X)
    hm = hard_mask(p, k)

    full = summarize(sweep(pack, cur_X, cur_y))
    hard = summarize(sweep(pack, cur_X[hm], cur_y[hm]))
    rand_runs = []
    for s in range(N_RANDOM):
        rm = np.zeros(n, dtype=bool)
        rm[np.random.default_rng(1000 + s).choice(n, size=k, replace=False)] = True
        rand_runs.append(summarize(sweep(pack, cur_X[rm], cur_y[rm])))

    rand_mean = []
    for i, a in enumerate(ALPHAS):
        row = {"alpha": a}
        for m in METRICS:
            vals = np.array([r["sweep"][i][m] for r in rand_runs])
            row[m] = float(vals.mean())
            row[m + "_std"] = float(vals.std())
        rand_mean.append(row)
    rand_sel = [r["selection"] for r in rand_runs]

    out = {
        "pool_size": n, "kept_k": k,
        "pool_pos_rate": float(np.mean(cur_y)),
        "hard_pos_rate": float(np.mean(cur_y[hm])),
        "hard_from_sim_rate": float(np.mean(src[hm] == "sim")),
        "pool_from_sim_rate": float(np.mean(src == "sim")),
        "v1_abs_margin_mean_pool": float(np.mean(np.abs(p - 0.5))),
        "v1_abs_margin_mean_hard": float(np.mean(np.abs(p[hm] - 0.5))),
        "v1_abs_margin_max_hard": float(np.max(np.abs(p[hm] - 0.5))),
        "full_100pct": full,
        "hard_50pct": hard,
        "random_50pct_mean": rand_mean,
        "random_50pct_selected_alpha": [s["selected_alpha"] for s in rand_sel],
        "random_50pct_selected_nr_recall_mean": float(np.mean([s["selected_night_rain_recall"] for s in rand_sel])),
        "random_50pct_selected_nr_recall_std": float(np.std([s["selected_night_rain_recall"] for s in rand_sel])),
    }
    plot(name, out)
    return out


def plot(name: str, out: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    al = np.array(ALPHAS)
    for ax, m, title in ((axes[0], "night_rain_recall", "Recall night_rain (val thật)"),
                         (axes[1], "day_clear_f1", "F1 day_clear (val thật)")):
        ax.plot(al, [r[m] for r in out["full_100pct"]["sweep"]], "k:", marker=".", label="100 % kho sạch")
        ax.plot(al, [r[m] for r in out["hard_50pct"]["sweep"]], "C3-", marker="o", label="hard-mining 50 %")
        mu = np.array([r[m] for r in out["random_50pct_mean"]])
        sd = np.array([r[m + "_std"] for r in out["random_50pct_mean"]])
        ax.plot(al, mu, "C0-", marker="s", label=f"ngẫu nhiên 50 % (TB {N_RANDOM} seed)")
        ax.fill_between(al, mu - sd, mu + sd, color="C0", alpha=0.2)
        if m == "day_clear_f1":
            base = out["full_100pct"]["sweep"][0][m]
            ax.axhline(base - MAX_DAY_DROP, color="gray", ls="--", lw=1, label="sàn bảo vệ (−4 điểm)")
        ax.set_xlabel("alpha (tỷ lệ trọng số tổng hợp)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"ST2 · Hard-mining vs ngẫu nhiên ở cùng ngân sách · {name}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig_st2_hard_mining_{name}.png", dpi=120)
    plt.close(fig)


def main(names: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, pack in datasets(names):
        out = run_one(name, pack)
        report[name] = out
        print(f"[{name}] kho sạch {out['pool_size']} mẫu, giữ {out['kept_k']}; tỷ lệ dương kho/hard = "
              f"{out['pool_pos_rate']:.2f}/{out['hard_pos_rate']:.2f}; tỷ lệ sim kho/hard = "
              f"{out['pool_from_sim_rate']:.2f}/{out['hard_from_sim_rate']:.2f}; |p-0.5| TB kho/hard = "
              f"{out['v1_abs_margin_mean_pool']:.3f}/{out['v1_abs_margin_mean_hard']:.3f}")
        print("   alpha | NR recall full / hard / rand(TB±sd) | DC F1 full / hard / rand")
        for f, h, r in zip(out["full_100pct"]["sweep"], out["hard_50pct"]["sweep"], out["random_50pct_mean"]):
            print(f"   {f['alpha']:.2f}  | {f['night_rain_recall']:.3f} / {h['night_rain_recall']:.3f} / "
                  f"{r['night_rain_recall']:.3f}±{r['night_rain_recall_std']:.3f} | "
                  f"{f['day_clear_f1']:.3f} / {h['day_clear_f1']:.3f} / {r['day_clear_f1']:.3f}")
        fs, hs = out["full_100pct"]["selection"], out["hard_50pct"]["selection"]
        print(f"   alpha* full={fs['selected_alpha']} (NR {fs['selected_night_rain_recall']:.3f}), "
              f"hard={hs['selected_alpha']} (NR {hs['selected_night_rain_recall']:.3f}), "
              f"rand={out['random_50pct_selected_alpha']} (NR TB {out['random_50pct_selected_nr_recall_mean']:.3f}"
              f"±{out['random_50pct_selected_nr_recall_std']:.3f})")
    write_json(OUT_DIR / "st2_hard_mining.json", report)
    print(f"Đã ghi {OUT_DIR / 'st2_hard_mining.json'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["my", "P1", "P2"])

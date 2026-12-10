"""Plots + table for algo_compare.py (models/ac_*_T/curve.json -> results/algo_compare_T/)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    if Path(f).exists():
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = "Noto Sans CJK JP"
OUT = Path("results/algo_compare_T"); OUT.mkdir(parents=True, exist_ok=True)
RUNS = [("ac_ppo_T", "PPO", "#7D868F"), ("ac_sac_T", "SAC (HER 없음)", "#5BC0EB"), ("ac_sacher_T", "SAC + HER", "#E0A100")]
data = {k: json.loads((Path("models") / k / "curve.json").read_text()) for k, _, _ in RUNS if (Path("models") / k / "curve.json").exists()}

for xkey, xlabel, fname in (("step", "학습 스텝 (백만)", "curve_steps.png"), ("train_minutes", "학습 시간 (분, 평가 시간 제외)", "curve_time.png")):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for k, lab, col in RUNS:
        if k not in data:
            continue
        r = data[k]
        x = [row[xkey] / (1e6 if xkey == "step" else 1) for row in r]
        ax.plot(x, [100 * row["success"] for row in r], "-o", color=col, label=lab, lw=2, ms=4)
    ax.set_xlabel(xlabel); ax.set_ylabel("성공률 (%)"); ax.set_ylim(-3, 103); ax.grid(alpha=0.3)
    ax.set_title("T자 주차, 처음부터 학습 (100판 평가, 쉴드 켬)", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)

lines = ["| 알고리즘 | 스텝 | 최종 성공 | 최종 충돌 | 최고 성공 (스텝) | 학습 시간 (분) |", "|---|---|---|---|---|---|"]
for k, lab, _ in RUNS:
    if k not in data:
        continue
    r = data[k]; last = r[-1]; best = max(r, key=lambda x: (x["success"], -x["step"]))
    lines.append(f"| {lab} | {last['step']:,} | {100 * last['success']:.0f}% | {100 * last['collision']:.0f}% | "
                 f"{100 * best['success']:.0f}% ({best['step']:,}) | {last['train_minutes']:.0f} |")
(OUT / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

"""用已有结果画 README 的图: notebook 03 的输出和 reports/ 里的检索结果。

需要 matplotlib。请装在另一个环境里:它依赖 fontTools,而 pypdf 会用 fontTools 解析 PDF,
装进项目环境可能改变论文的文本提取结果。
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
IMAGES.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#191919", "#666666"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False,
})

# 1. 每道题的关键词覆盖率(notebook 03 的结果表)
cells = json.loads((ROOT / "notebooks/03_evaluation.ipynb").read_text(encoding="utf-8"))["cells"]
tables = ["".join(o["data"]["text/plain"]) for c in cells for o in c.get("outputs", []) if "text/plain" in o.get("data", {})]
table = next(t for t in tables if "keyword_coverage" in t)
coverage = [float(m) for m in re.findall(r"True +([\d.]+)", table, re.M)]
labels = ["Transformer 的主要创新", "多头注意力", "位置编码", "BERT 的“双向”", "掩码语言模型", "下一句预测",
          "Adam 结合的两种方法", "Adam 的两个矩估计", "Adam 的偏差修正"]
assert len(coverage) == len(labels)
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(labels[::-1], [v * 100 for v in coverage[::-1]], 0.6, color=BLUE)
ax.bar_label(bars, fmt="%.0f%%", padding=4)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 110)
ax.set_xlabel("回答中出现的预期关键词比例(%)")
ax.set_title(f"9 道知识库内问题的关键词覆盖率(平均 {sum(coverage) / 9:.1%})", loc="left")
fig.tight_layout()
fig.savefig(IMAGES / "keyword_coverage.png", dpi=150, facecolor="white")

# 2. 位置编码问题: 公式所在段落在检索和重排后的名次(top_k = 10)
with open(ROOT / "reports/position_question_ranks.csv", encoding="utf-8-sig") as f:
    rows = [r for r in csv.DictReader(f) if r["top_k"] == "10"]
names = [f"{'notebook 原设置' if r['mode'] == 'notebook' else '去掉文件路径'}\nchunk {r['chunk_size']}" for r in rows]
fig, ax = plt.subplots(figsize=(8, 4.4))
for shift, key, label, color in ((-0.16, "retriever_rank", "向量检索", BLUE), (0.16, "rerank_rank", "重排之后", ORANGE)):
    bars = ax.bar([i + shift for i in range(len(rows))], [int(float(r[key])) for r in rows], 0.3, label=label, color=color)
    ax.bar_label(bars, fmt="第 %d", padding=3, bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=3)
ax.axhline(3.5, color=MUTED, linewidth=1, linestyle="--")
ax.text(len(rows) - 0.5, 3.6, "虚线以下才会\n交给大模型", color=MUTED, va="bottom", ha="left", fontsize=9)
ax.set_xticks(range(len(rows)), names)
ax.tick_params(axis="x", colors=INK, length=0)
ax.set_xlim(-0.5, len(rows) + 0.2)
ax.set_ylim(0, 11.5)
ax.set_ylabel("名次(越小越好)")
ax.set_title("位置编码公式所在段落的名次", loc="left")
ax.legend(frameon=False, loc="upper left", ncols=2)
fig.tight_layout()
fig.savefig(IMAGES / "reranker_bottleneck.png", dpi=150, facecolor="white")

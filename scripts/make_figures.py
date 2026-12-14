"""Paper figures -> docs/figures/fig{1,2,3}.{pdf,png}.  python3 scripts/make_figures.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#191919", "text.color": "#191919",
                     "pdf.fonttype": 42, "savefig.dpi": 300})
BLUE, ORANGE, AQUA, GRAY, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#666666"
D = "docs/figures/"


def save(fig, n):
    fig.savefig(D + n + ".pdf", bbox_inches="tight"); fig.savefig(D + n + ".png", bbox_inches="tight"); plt.close(fig)


# ---------- Figure 1: pipeline ----------
fig, ax = plt.subplots(figsize=(7.0, 2.2)); ax.set_xlim(-1, 101); ax.set_ylim(-4, 33); ax.axis("off")
def box(x, y, w, h, t, fc="#ffffff", ec="#666666", bold=False, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)
def arr(x0, y0, x1, y1, c="#666666"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
box(0, 11, 8, 10, "user\naudio x")
box(12, 20, 27, 11, "recognizer + history prompt (Fc)\nN-best, LM + ILM rescoring,\nnumber fallback", fs=6.1)
box(12, 1, 27, 11, "recognizer + history +\npredicted replies (FcRp)\nN-best, LM + ILM rescoring", fs=6.1)
box(43, 22.5, 7, 6, "h0", bold=True, fs=7.5); box(43, 3.5, 7, 6, "h1", bold=True, fs=7.5)
box(54, 10, 15, 12, "word alignment\n→ candidate edits\ne1, …, ek", fs=6.1)
box(73, 8, 16, 16, "CTC judge\n(external, no LM)\nkeep e if\nΔCTC(e) ≥ 0", fc="#e9f2fc", ec=BLUE)
box(92.5, 11, 8, 10, "final\noutput")
arr(8, 18, 12, 25.5); arr(8, 14, 12, 6.5)
arr(39, 25.5, 43, 25.5); arr(39, 6.5, 43, 6.5)
arr(50, 25.5, 54, 19); arr(50, 6.5, 54, 13)
arr(69, 16, 73, 16, BLUE); arr(89, 16, 92.5, 16, BLUE)
ax.plot([4, 4, 81, 81], [11, -2, -2, 5], color=BLUE, lw=0.8, ls=(0, (3, 2)))
ax.annotate("", (81, 8), (81, 5), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
ax.text(42.5, -3.6, "same audio x, scored by an independent CTC model (only turns with at least one edit, 17–29%)", fontsize=6.2, color=INK2, ha="center")
ax.text(81, 30.5, "ΔCTC(e) = log P(h0 with e | x) − log P(h0 | x)", fontsize=6.2, color=INK2, ha="center")
save(fig, "fig1_pipeline")

# ---------- Figure 2: dot plot of WER change vs h0 with 95% CI ----------
S = [("B", "large-v3", "SpokenWOZ test"), ("P", "large-v3", "AppTek A"), ("R", "large-v3", "AppTek B"), ("H", "large-v3", "HVB"),
     ("D", "large-v3", "SpokenWOZ dev"), ("MD", "medium.en", "SpokenWOZ dev"), ("MH", "medium.en", "HVB"),
     ("TD", "turbo", "SpokenWOZ dev"), ("TH", "turbo", "HVB"), ("OD", "OWSM v3.1", "SpokenWOZ dev"), ("OH", "OWSM v3.1", "HVB")]
SYS = [("kfn", "negation guard (KFn)", GRAY, "s"), ("civ_ac", "self-verification", ORANGE, "D"),
       ("ctc", "CTC verification", BLUE, "o"), ("pv", "CTC rescoring + verification", AQUA, "^")]
fig, ax = plt.subplots(figsize=(3.5, 4.6))
for i, (k, asr, st) in enumerate(S):
    r = json.load(open(f"runs/civ/abl2_{k}.json"))["results"]; pv = json.load(open(f"runs/civ/poolv_{k}.json"))["fc_ctc"]
    y = -i * 1.0
    if i % 2 == 0:
        ax.axhspan(y - 0.5, y + 0.5, color="#f4f4f4", lw=0, zorder=0)
    for j, (s, lab, c, m) in enumerate(SYS):
        d = pv if s == "pv" else r[s]; yy = y + (1.5 - j) * 0.19
        ax.errorbar(100 * d["delta"], yy, xerr=[[100 * (d["delta"] - d["ci95"][0])], [100 * (d["ci95"][1] - d["delta"])]], fmt=m, ms=4.2,
                    color=c, mec="white", mew=0.5, elinewidth=1.0, capsize=0, zorder=3, label=lab if i == 0 else None)
ax.axvline(0, color="#191919", lw=0.6, zorder=1)
ax.axhline(-3.5, color=INK2, lw=0.5, ls=":")
ax.set_yticks([-i for i in range(len(S))]); ax.set_yticklabels([f"{st}\n{asr}" for _, asr, st in S], fontsize=6.6, linespacing=1.0)
ax.set_ylim(-len(S) + 0.5, 0.5); ax.set_xlabel("WER change vs. h0 (points, 95% CI)")
ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.text(1.02, -1.5, "large-v3, evaluation sets", rotation=-90, transform=ax.get_yaxis_transform, ha="left", va="center", fontsize=6.6, color=INK2)
ax.text(1.02, -7.0, "other settings", rotation=-90, transform=ax.get_yaxis_transform, ha="left", va="center", fontsize=6.6, color=INK2)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.085), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=1.0)
save(fig, "fig2_wer_change")

# ---------- Figure 3: ROC of edit evidence (SpokenWOZ test) ----------
R = [json.loads(l) for l in open("runs/civ/fig3_edits_B.jsonl")]
y = np.array([r["good"] for r in R], bool)
def roc(s):
    o = np.argsort(-s, kind="mergesort"); yy = y[o]; tp = np.r_[0, np.cumsum(yy)] / yy.sum; fp = np.r_[0, np.cumsum(~yy)] / (~yy).sum
    auc = np.trapezoid(tp, fp); return fp, tp, auc
fig, ax = plt.subplots(figsize=(3.4, 3.1))
E = [("d_ctc", "CTC, wav2vec 2.0", BLUE, "-"), ("d_mms", "CTC, MMS", AQUA, "-"), ("d_self", "self-verification", ORANGE, "--"),
     ("d_lm", "LLM text (Qwen2.5-7B)", GRAY, ":")]
for k, lab, c, ls in E:
    s = np.array([r[k] for r in R]); fp, tp, auc = roc(s)
    ax.plot(fp, tp, color=c, ls=ls, lw=1.6, label=f"{lab}  (AUC {auc:.2f})")
    op_tp, op_fp = (s[y] >= 0).mean, (s[~y] >= 0).mean
    ax.plot(op_fp, op_tp, "o", ms=5, color=c, mec="white", mew=0.8, zorder=4)
ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6)
ax.set_xlabel("harmful edits kept (false-positive rate)"); ax.set_ylabel("helpful edits kept (true-positive rate)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(color="#eeeeee", lw=0.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=6.4, handlelength=2.2)
save(fig, "fig3_roc")
print("ok")

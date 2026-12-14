"""Analysis figures -> docs/figures/fig4_threshold, fig5_accents (.pdf/.png).  python3 scripts/make_figures2.py
Input: runs/civ/analysis_sweep.json (scripts/civ_analysis.py build)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#191919", "text.color": "#191919",
                     "pdf.fonttype": 42, "savefig.dpi": 300})
BLUE, ORANGE, AQUA, GRAY, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#666666"
D = "docs/figures/"
S = json.load(open("runs/civ/analysis_sweep.json"))


def save(fig, n):
    fig.savefig(D + n + ".pdf", bbox_inches="tight"); fig.savefig(D + n + ".png", bbox_inches="tight"); plt.close(fig)


# ---------- Figure 4: decision threshold ----------
TAUS = ["-8", "-4", "-2", "-1", "-0.5", "0", "0.5", "1", "2", "4", "8"]
COL = {"large-v3": BLUE, "medium.en": ORANGE, "turbo": AQUA, "OWSM v3.1": GRAY}
PANELS = [("SpokenWOZ", [("B", "large-v3", "-"), ("D", "large-v3", "--"), ("MD", "medium.en", "--"), ("TD", "turbo", "--"), ("OD", "OWSM v3.1", "--")]),
          ("AppTek", [("P", "large-v3", "-"), ("R", "large-v3", ":")]),
          ("HVB", [("H", "large-v3", "-"), ("MH", "medium.en", "-"), ("TH", "turbo", "-"), ("OH", "OWSM v3.1", "-")])]
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3), sharey=True)
x = np.arange(len(TAUS))
for ax, (title, ss) in zip(axs, PANELS):
    for k, asr, ls in ss:
        y = [100 * (S[k]["sweep"][t] - S[k]["sweep"]["0"]) for t in TAUS]
        lab = {"B": "large-v3 test", "D": "large-v3 dev", "MD": "medium.en dev", "TD": "turbo dev", "OD": "OWSM dev",
               "P": "large-v3, set A", "R": "large-v3, set B", "H": "large-v3", "MH": "medium.en", "TH": "turbo", "OH": "OWSM v3.1"}[k]
        ax.plot(x, y, ls, color=COL[asr], lw=1.4, marker="o", ms=3.2, label=lab, markeredgecolor="white", markeredgewidth=0.5)
    ax.axvline(5, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(["" if t in ("-0.5", "0.5") else t.replace("-", "\u2212") for t in TAUS], fontsize=6.4)
    ax.set_title(title, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=5.8, frameon=False, loc="upper left" if title != "HVB" else "upper left", handlelength=2.2)
axs[0].set_ylabel(r"WER change vs. $\tau=0$ (points)")
fig.supxlabel(r"decision threshold $\tau$ (keep an edit if $\Delta_{\mathrm{CTC}}\geq\tau$, nats)", fontsize=8, y=-0.04)
save(fig, "fig4_threshold")

# ---------- Figure 5: AppTek accents (sets A and B pooled) ----------
acc = {}
for k in ("P", "R"):
    for a, v in S[k]["accents"].items:
        z = acc.setdefault(a, [0.0, 0.0, 0])
        z[0] += v["h0"] * v["words"]; z[1] += v["ctc"] * v["words"]; z[2] += v["words"]
NAMES = {"en-AU": "Australia", "en-CA": "Canada", "en-CN": "China", "en-GB": "England", "en-GB_SCT": "Scotland",
         "en-GB_WLS": "Wales", "en-IE": "Ireland", "en-IN": "India", "en-MX": "Mexico", "en-SG": "Singapore",
         "en-US_Aave": "US (AAVE)", "en-US_General": "US (General)", "en-US_Southern": "US (Southern)", "en-ZA": "South Africa"}
rows = sorted(((NAMES[a], 100 * v[0] / v[2], 100 * v[1] / v[2]) for a, v in acc.items), key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for i, (n, h0, c) in enumerate(rows):
    ax.plot([c, h0], [i, i], color="#cccccc", lw=1.2, zorder=1)
    ax.scatter([h0], [i], s=22, color=GRAY, zorder=2, edgecolor="white", linewidth=0.6, label=r"$h_0$" if i == 0 else None)
    ax.scatter([c], [i], s=22, color=BLUE, zorder=3, edgecolor="white", linewidth=0.6, label="CTC verification" if i == 0 else None)
    ax.text(max(h0, c) + 0.4, i, f"{100 * (c - h0) / h0:+.1f}%", va="center", fontsize=6.2, color=INK2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
ax.set_xlabel("WER (%)"); ax.set_xlim(min(r[2] for r in rows) - 0.8, max(r[1] for r in rows) + 2.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=6.4, frameon=False, loc="lower right")
save(fig, "fig5_accents")
for r in rows:
    print(f"{r[0]:15s} {r[1]:.2f} {r[2]:.2f} {100*(r[2]-r[1])/r[1]:+.1f}%")

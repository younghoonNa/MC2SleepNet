"""Scorer against model for three test nights: the most accurate, the median and the least accurate one.

    python scripts/hypnograms.py --run runs/fine --data data/shhs --out assets/hypnograms.png

Uses NIGHTS_mf1.npz, written by `train.py test`. Nights are ranked by accuracy with the 21 predictions of each epoch added up.
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc2sleepnet.metrics import scores
from mc2sleepnet.stage import load_model, probabilities

INK, GREY, BLUE, RED = "#191919", "#666666", "#257de0", "#ec4647"
ROW = np.array([0, 2, 3, 4, 1])                                             # W, REM, N1, N2, N3 from the top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    nights = np.load(Path(a.run) / "NIGHTS_mf1.npz")["all"]
    x, y, start = (np.load(Path(a.data) / "arrays" / f"test_{k}.npy", mmap_mode="r") for k in ("x", "y", "start"))
    acc = np.trace(nights, axis1=1, axis2=2) / nights.sum((1, 2))
    order = np.argsort(-acc, kind="stable")
    net = load_model(Path(a.run) / "best_mf1.pt")
    fig = plt.figure(figsize=(12, 10.2), facecolor="white")
    outer = fig.add_gridspec(3, 1, hspace=0.42, left=0.085, right=0.985, top=0.955, bottom=0.05)
    for k, (title, rank) in enumerate((("Most accurate night", 0), ("Median night", len(order) // 2), ("Least accurate night", len(order) - 1))):
        i = order[rank]
        s = slice(start[i], start[i + 1])
        true, guess = np.asarray(y[s]).astype(int), probabilities(net, np.array(x[s])).argmax(1)
        c = np.bincount(true * 5 + guess, minlength=25).reshape(5, 5)
        r = scores(c)
        assert abs(r["acc"] - acc[i]) < 0.01, (r["acc"], acc[i])            # same night, same model
        r = scores(nights[i])
        hours = np.arange(len(true) + 1) / 120
        inner = outer[k].subgridspec(3, 1, height_ratios=(1, 1, 0.16), hspace=0.12)
        for j, (name, z, color) in enumerate((("Scorer", true, INK), ("Model", guess, BLUE))):
            ax = fig.add_subplot(inner[j])
            ax.stairs(ROW[z], hours, baseline=None, color=color, lw=1.3)
            edge = np.flatnonzero(np.diff(np.r_[0, z == 4, 0]))                 # REM periods as thick bars
            ax.hlines(np.ones(len(edge) // 2), hours[edge[::2]], hours[edge[1::2]], color=color, lw=4.5)
            ax.set(yticks=range(5), yticklabels=["W", "REM", "N1", "N2", "N3"], ylim=(4.5, -0.6), xlim=(0, hours[-1]), xticklabels=[])
            ax.set_ylabel(name, color=color, fontsize=11, fontweight="bold", labelpad=8)
            ax.grid(axis="y", color="#e6e6e6", lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=9, colors=GREY)
            ax.spines[:].set_visible(False)
            if j == 0:
                ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
                ax.set_title(f"accuracy {100 * r['acc']:.1f} %,  kappa {r['kappa']:.2f},  rank {rank + 1:,} of {len(order):,}", loc="right", fontsize=11, color=GREY, pad=8)
        ax = fig.add_subplot(inner[2])
        wrong = np.flatnonzero(true != guess)
        ax.bar(hours[wrong], 1, width=1 / 120, align="edge", color=RED, lw=0)
        ax.set(xlim=(0, hours[-1]), ylim=(0, 1), yticks=[0.5], yticklabels=["differs"])
        ax.set_facecolor("#f3f3f3")
        ax.tick_params(length=0, labelsize=9, colors=GREY)
        ax.spines[:].set_visible(False)
        if k == 2:
            ax.set_xlabel("Hours", fontsize=10, color=GREY)
        print(title, f"acc {100 * r['acc']:.2f} mf1 {100 * r['mf1']:.1f} kappa {r['kappa']:.3f} epochs {len(true)} differ {len(wrong)}", "typical amplitude %.1f uV" % np.median(np.asarray(x[s]).std(1)), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()

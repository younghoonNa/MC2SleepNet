"""Sleep stages of one night from one EEG channel of an EDF file.

    python predict.py night.edf --list                                                  # names of the channels
    python predict.py night.edf --channel C4 --ref A1 --weights mc2sleepnet_eight_cohorts.pt --out night.csv --plot night.png

Leave out --ref when the channel is already a difference (C4-A1, EEG, C3_M2 ...). Runs on a CPU too.
"""
import argparse, csv, re, sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import filtfilt

from mc2sleepnet.data import STAGES
from mc2sleepnet.model import MC2SleepNet
from mc2sleepnet.signal import spectrogram

sys.path.insert(0, str(Path(__file__).resolve().parent / "preprocess"))
from shhs import BAND, EPOCH, read_edf, to_100, zero_frame

L = 21


def channels(path):
    """Channel names as they are written in the file."""
    with open(path, "rb") as f:
        head = f.read(256)
        if head[192:197] == b"EDF+D":
            sys.exit("This EDF+ file has gaps between its records (EDF+D), which is not supported.")
        n = int(head[252:256])
        h = f.read(n * 16)
    return [h[16 * i: 16 * i + 16].decode("latin1").strip() for i in range(n)]


def load_night(path, channel, ref=None):
    """One channel, or the difference of two, in microvolts at 100 Hz, 0.3-40 Hz, as (epochs, 3000)."""
    short = lambda s: re.sub(r"\W", "", s)
    known = {short(c).lower(): short(c) for c in channels(path)}
    want = []
    for c in [channel] + ([ref] if ref else []):
        if short(c).lower() not in known:
            sys.exit(f"No channel {c!r} in this file. It has: {', '.join(channels(path))}")
        want.append(known[short(c).lower()])
    sig = read_edf(path, want)
    x, fs = sig[want[0]]
    if ref:
        if sig[want[1]][1] != fs:
            sys.exit("The channel and its reference have different sampling rates.")
        x = x - sig[want[1]][0]
    x = filtfilt(BAND, 1.0, to_100(x, fs), padlen=300)
    return x[: len(x) // EPOCH * EPOCH].reshape(-1, EPOCH).astype(np.float32)


def load_model(path, device="cpu"):
    kept = torch.load(path, map_location=device, weights_only=True)
    model = MC2SleepNet().to(device).eval()
    model.load_state_dict(kept["model"])
    return model, kept["scale"]["m"].to(device), kept["scale"]["s"].to(device)


@torch.no_grad()
def stages(net, x, size=512):
    """Probabilities (epochs, 5): mean of the up to 21 windows that cover an epoch. x: (epochs, 3000) in microvolts."""
    model, m, s = net
    x = torch.from_numpy(np.ascontiguousarray(x)).to(m.device)
    n = len(x)
    if n < L:
        sys.exit(f"At least {L} epochs (10.5 min) are needed, this recording has {n}.")
    z = torch.cat([torch.stack([model.raw(b), model.spec((spectrogram(b) - m) / s)], 1) for b in x.split(size)])
    first = torch.arange(n - L + 1, device=m.device)
    total = torch.zeros(n, 5, device=m.device)
    for f in first.split(size):
        i = f.unsqueeze(1) + torch.arange(L, device=m.device)
        total.index_add_(0, i.flatten(), model.sequence(*z[i].unbind(2))[0].softmax(-1).flatten(0, 1))
    return (total / total.sum(1, keepdim=True)).cpu().numpy()


def plot(path, guess):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row = np.array([0, 2, 3, 4, 1, np.nan])[guess]                          # W, REM, N1, N2, N3 from the top
    fig, ax = plt.subplots(figsize=(12, 2.6), layout="constrained")
    ax.stairs(row, np.arange(len(row) + 1) / 120, baseline=None, color="#2a78d6", lw=1.3)
    ax.set(yticks=range(5), yticklabels=["W", "REM", "N1", "N2", "N3"], ylim=(4.4, -0.4), xlim=(0, len(row) / 120), xlabel="Hours")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("edf")
    p.add_argument("--list", action="store_true", help="print the channel names and stop")
    p.add_argument("--channel", help="EEG channel, best C4 or C3 against the opposite ear")
    p.add_argument("--ref", help="channel to subtract")
    p.add_argument("--weights", help="checkpoint of train.py, e.g. runs/fine/best_mf1.pt")
    p.add_argument("--out", help="CSV with the stage and the five probabilities of every epoch")
    p.add_argument("--plot", help="picture of the hypnogram (needs matplotlib)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.list:
        return print("\n".join(channels(a.edf)))
    if not a.channel or not a.weights:
        p.error("--channel and --weights are needed")
    x = load_night(a.edf, a.channel, a.ref)
    flat = zero_frame(x)                                                    # no signal: left out, as in the training data
    size = float(np.median(x[~flat].std(1))) if (~flat).any() else 0.0
    if not 2 < size < 200:
        print(f"Warning: the typical amplitude is {size:.3g} microvolts. Check the channel and its unit.", file=sys.stderr)
    prob = np.full((len(x), 5), np.nan)
    prob[~flat] = stages(load_model(a.weights, a.device), x[~flat])
    guess = np.where(flat, 5, np.nan_to_num(prob).argmax(1))
    names = STAGES + ("?",)
    with open(a.out or Path(a.edf).with_suffix(".stages.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "start_s", "stage"] + [f"p_{k}" for k in STAGES])
        w.writerows([i + 1, 30 * i, names[g]] + ["" if np.isnan(v) else f"{v:.4f}" for v in q] for i, (g, q) in enumerate(zip(guess, prob)))
    print(f"{len(x)} epochs, " + ", ".join(f"{k} {np.sum(guess == i) / 2:.1f} min" for i, k in enumerate(names) if k != "?" or flat.any()))
    if a.plot:
        plot(a.plot, guess)


if __name__ == "__main__":
    main()

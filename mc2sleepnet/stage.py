"""Sleep stages of a night from one EEG channel.

    mc2sleepnet night.edf                                     # finds the EEG channel, writes night.stages.csv
    mc2sleepnet night.edf --channel C4 --ref A1 --plot night.png
    mc2sleepnet *.edf --out results/                          # many nights
    mc2sleepnet night.edf --list                              # names of the channels

In Python:

    from mc2sleepnet import stage_edf, stage_array
    night = stage_edf("night.edf")                            # or channel="C4", ref="A1"
    night.stages, night.probabilities                         # one stage and five probabilities for every 30 s
    night = stage_array(x, fs)                                # a signal in microvolts

The built-in model was trained on eight cohorts and runs on ONNX Runtime. A checkpoint of train.py (.pt) can be given
as well; it needs PyTorch. For research only, not a medical device.
"""
import argparse, csv, os, sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .edf import channels, guess, load_night, prepare, zero_frame

STAGES = ("W", "N1", "N2", "N3", "REM")
L = 21


@dataclass
class Night:
    stages: list                                              # W, N1, N2, N3, REM, or ? where the channel holds no signal
    probabilities: np.ndarray                                 # (epochs, 5) in the order of STAGES, nan for ?
    channel: str = ""
    amplitude: float = float("nan")                           # typical SD of an epoch in microvolts

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "start_s", "stage"] + [f"p_{k}" for k in STAGES])
            w.writerows([i + 1, 30 * i, s] + ["" if np.isnan(v) else f"{v:.4f}" for v in p] for i, (s, p) in enumerate(zip(self.stages, self.probabilities)))

    def plot(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = ("W", "REM", "N1", "N2", "N3")
        y = np.array([rows.index(s) if s in rows else np.nan for s in self.stages])
        fig, ax = plt.subplots(figsize=(12, 2.6), layout="constrained")
        ax.stairs(y, np.arange(len(y) + 1) / 120, baseline=None, color="#257de0", lw=1.3)
        ax.set(yticks=range(5), yticklabels=rows, ylim=(4.4, -0.4), xlim=(0, len(y) / 120), xlabel="Hours")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=160)
        plt.close(fig)

    def __str__(self):
        part = [f"{k} {self.stages.count(k) / 2:.1f} min" for k in STAGES + ("?",) if k != "?" or "?" in self.stages]
        return f"{len(self.stages)} epochs, " + ", ".join(part)


@lru_cache(maxsize=2)
def _onnx():
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = min(8, os.cpu_count() or 1)      # more does not help and gets in the way of others
    a, b = (ort.InferenceSession(str(Path(__file__).parent / "onnx" / f"{k}.onnx"), o, providers=["CPUExecutionProvider"]) for k in ("epoch", "sequence"))
    return (lambda x: a.run(None, {"x": x})[0]), (lambda z: b.run(None, {"z": z})[0])


@lru_cache(maxsize=2)
def _torch(path, device):
    import torch
    from .model import MC2SleepNet
    from .signal import spectrogram
    kept = torch.load(path, map_location=device, weights_only=True)
    model = MC2SleepNet().to(device).eval()
    model.load_state_dict(kept["model"])
    m, s = (kept["scale"][k].to(device) for k in "ms")

    @torch.no_grad()
    def epoch(x):
        x = torch.from_numpy(x).to(device)
        return torch.stack([model.raw(x), model.spec((spectrogram(x) - m) / s)], 1).cpu().numpy()

    @torch.no_grad()
    def sequence(z):
        return model.sequence(*torch.from_numpy(z).to(device).unbind(2))[0].softmax(-1).cpu().numpy()

    return epoch, sequence


def load_model(weights=None, device="cpu"):
    """The built-in model, or a checkpoint of train.py."""
    return _torch(str(weights), device) if weights else _onnx()


def probabilities(net, x, size=64):
    """(epochs, 3000) in microvolts -> (epochs, 5): mean of the up to 21 windows that cover an epoch."""
    epoch, sequence = net
    x, n = np.ascontiguousarray(x, dtype=np.float32), len(x)
    if n < L:
        raise ValueError(f"At least {L} epochs (10.5 min) are needed, this recording has {n}.")
    z = np.concatenate([epoch(x[i: i + size]) for i in range(0, n, size)])
    total = np.zeros((n, 5))
    for a in range(0, n - L + 1, size):
        i = np.arange(a, min(a + size, n - L + 1))[:, None] + np.arange(L)
        np.add.at(total, i.ravel(), sequence(z[i]).reshape(-1, 5))
    return total / total.sum(1, keepdims=True)


def _night(x, net, channel=""):
    flat = zero_frame(x)                                      # no signal: left out, as in the training data
    size = float(np.median(x[~flat].std(1))) if (~flat).any() else 0.0
    if size < 0.1:
        raise ValueError("This channel holds almost no signal. Please choose another one.")
    if not 2 < size < 200:
        print(f"Warning: the typical amplitude is {size:.3g} microvolts. Check the channel and its unit.", file=sys.stderr)
    p = np.full((len(x), 5), np.nan)
    p[~flat] = probabilities(net, x[~flat])
    return Night(["?" if f else STAGES[q.argmax()] for f, q in zip(flat, np.nan_to_num(p))], p, channel, size)


def stage_edf(path, channel=None, ref=None, weights=None, device="cpu"):
    """Stages of one EDF file. Without `channel` the best EEG channel is chosen."""
    if channel is None:
        channel, ref = guess(channels(path))
    return _night(load_night(path, channel, ref), load_model(weights, device), f"{channel} minus {ref}" if ref else channel)


def stage_array(x, fs, weights=None, device="cpu"):
    """Stages of a signal in microvolts, sampled at `fs` Hz."""
    return _night(prepare(np.asarray(x).ravel(), fs), load_model(weights, device))


def main():
    p = argparse.ArgumentParser(prog="mc2sleepnet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("edf", nargs="+", help="one EDF file or several")
    p.add_argument("--list", action="store_true", help="print the channel names and stop")
    p.add_argument("--channel", help="EEG channel, best C4 or C3 against the opposite ear (default: chosen by name)")
    p.add_argument("--ref", help="channel to subtract")
    p.add_argument("--out", help="CSV file, or a folder if there are several recordings (default: next to the EDF)")
    p.add_argument("--plot", nargs="?", const="", help="picture of the hypnogram (needs matplotlib)")
    p.add_argument("--weights", help="checkpoint of train.py instead of the built-in model (needs PyTorch)")
    p.add_argument("--device", default="cpu", help="cpu or cuda, only with --weights")
    a = p.parse_args()
    if a.ref and not a.channel:
        p.error("--ref needs --channel")
    many, failed = len(a.edf) > 1, 0
    if many and a.plot:
        p.error("--plot takes no name if there are several recordings")
    if many and a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    for path in map(Path, a.edf):
        try:
            if a.list:
                print("\n".join(channels(path)))
                continue
            night = stage_edf(path, a.channel, a.ref, a.weights, a.device)
            out = Path(a.out) / f"{path.stem}.stages.csv" if many and a.out else Path(a.out) if a.out else path.with_suffix(".stages.csv")
            night.to_csv(out)
            print(f"{path.name} [{night.channel}]: {night}\n  -> {out}")
            if a.plot is not None:
                night.plot(a.plot or out.with_suffix(".png"))
        except (ValueError, OSError) as e:
            failed += 1
            print(f"{path.name}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

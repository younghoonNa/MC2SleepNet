"""EDF files and the preparation of one EEG channel: 100 Hz, 0.3-40 Hz, 30-s epochs. Needs numpy and scipy only."""
import re

import numpy as np
from scipy.signal import filtfilt, firwin, resample_poly

FS, EPOCH = 100, 3000
UNIT = {"mv": 1e3, "v": 1e6}                                  # to microvolts
BAND = firwin(101, [0.3, 40.0], fs=FS, pass_zero=False)


def read_edf(path, wanted):
    """Wanted channels in microvolts (names compared without punctuation, as edfread.m does)."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns, records, seconds = int(head[252:256]), int(head[236:244]), float(head[244:252])
        h = f.read(ns * 256)
        raw = np.frombuffer(f.read(), dtype="<i2")
    field = lambda start, width: [h[ns * start + i * width: ns * start + (i + 1) * width].decode("latin1").strip() for i in range(ns)]
    label = [re.sub(r"\W", "", x) for x in field(0, 16)]
    unit = field(96, 8)
    pmin, pmax, dmin, dmax = (np.array(field(s, 8), dtype=float) for s in (104, 112, 120, 128))
    n = np.array(field(216, 8), dtype=int)
    per = int(n.sum())
    records = min(records, raw.size // per) if records > 0 else raw.size // per
    raw = raw[: records * per].reshape(records, per)
    at = np.concatenate([[0], np.cumsum(n)])
    out = {}
    for w in wanted:
        i = label.index(w)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        x = raw[:, at[i]: at[i + 1]].reshape(-1).astype(np.float64)
        out[w] = ((x * gain + (pmax[i] - gain * dmax[i])) * UNIT.get(unit[i].lower(), 1.0), n[i] / seconds)
    return out


def to_100(x, fs):
    fs = int(round(fs))
    if fs == FS:
        return x
    g = np.gcd(fs, FS)
    return resample_poly(x, FS // g, fs // g)


def zero_frame(epochs):
    """True for epochs with a 2-s spectrogram frame that is exactly zero."""
    z = (epochs.reshape(len(epochs), 30, FS) == 0).all(2)
    return (z[:, 1:] & z[:, :-1]).any(1)


def channels(path):
    """Channel names as they are written in the file."""
    with open(path, "rb") as f:
        head = f.read(256)
        if len(head) < 256 or head[:8].strip() != b"0":
            raise ValueError(f"{path} is not an EDF file (BDF and other formats are not supported).")
        if head[192:197] == b"EDF+D":
            raise ValueError("This EDF+ file has gaps between its records (EDF+D), which is not supported.")
        n = int(head[252:256])
        h = f.read(n * 16)
    return [h[16 * i: 16 * i + 16].decode("latin1").strip() for i in range(n)]


def guess(names):
    """Best EEG channel and its reference (or None): C4 or C3 against the opposite ear, then any other EEG."""
    s = [re.sub(r"[^a-z0-9_]", "", n.lower()) for n in names]
    find = lambda p: next((names[i] for i, v in enumerate(s) if re.search(p, v)), None)
    for c, ear in (("c4", "[am]1"), ("c3", "[am]2")):
        both = find(rf"(^|eeg)_*{c}_*{ear}")
        if both:
            return both, None
        one = find(rf"^(eeg)?_*{c}(ref|le)?$")
        if one:
            return one, find(rf"^(eeg)?_*{ear}(ref|le)?$")
    for p in (r"^eeg$", "c4", "c3", "^eeg", r"(fpz|cz|pz|oz|f[34]|o[12])"):
        if find(p):
            return find(p), None
    raise ValueError(f"No EEG channel found, please name one. The file has: {', '.join(names)}")


def prepare(x, fs):
    """A signal in microvolts -> (epochs, 3000) at 100 Hz, 0.3-40 Hz."""
    if len(x) < 21 * 30 * fs:
        raise ValueError("The recording is too short: at least 10.5 minutes are needed.")
    x = filtfilt(BAND, 1.0, to_100(np.asarray(x, dtype=np.float64), fs), padlen=300)
    return x[: len(x) // EPOCH * EPOCH].reshape(-1, EPOCH).astype(np.float32)


def load_night(path, channel, ref=None):
    """One channel of an EDF file, or the difference of two, as `prepare` returns it."""
    short = lambda s: re.sub(r"\W", "", s)
    names = channels(path)
    known = {short(c).lower(): short(c) for c in names}
    want = []
    for c in [channel] + ([ref] if ref else []):
        if short(c).lower() not in known:
            raise ValueError(f"No channel {c!r} in this file. It has: {', '.join(names)}")
        want.append(known[short(c).lower()])
    sig = read_edf(path, want)
    x, fs = sig[want[0]]
    if ref:
        if sig[want[1]][1] != fs:
            raise ValueError("The channel and its reference have different sampling rates.")
        x = x - sig[want[1]][0]
    return prepare(x, fs)

"""Installable sleep stagers, as they are, on the open HMC database (151 nights, Haaglanden Medisch Centrum).

    wget -r -N -c -np https://physionet.org/files/hmc-sleep-staging/1.1/        # data, CC BY 4.0
    pip install mc2sleepnet && python scripts/hmc.py RECORDINGS mc2sleepnet     # RECORDINGS: folder with SN001.edf ...
    pip install yasa        && python scripts/hmc.py RECORDINGS yasa
    pip install gssc        && python scripts/hmc.py RECORDINGS gssc

Nothing is trained or tuned on HMC. Every 30-s epoch with a stage of the scorer counts.
"""
import argparse, contextlib, io, warnings
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
INPUTS = {"mc2sleepnet": ("C4", "C3"), "yasa": ("C4", "C3", "C4+EOG+EMG"), "gssc": ("C4", "C3", "C4+C3+EOG")}
EEG = {"C4": "EEG C4-M1", "C3": "EEG C3-M2"}


def truth(edf):
    rows = [line.split(",") for line in open(edf.with_name(f"{edf.stem}_sleepscoring.txt")).read().splitlines()[1:]]
    rows = [(int(float(r[2])) // 30, STAGES[r[4].strip()]) for r in rows if r[4].strip() in STAGES]
    y = np.full(max(i for i, _ in rows) + 1, -1)
    for i, s in rows:
        y[i] = s
    return y


def mc2sleepnet(edf, use):
    from mc2sleepnet import stage_edf
    return [("W", "N1", "N2", "N3", "REM", "?").index(s) for s in stage_edf(edf, channel=EEG[use]).stages]


def yasa(edf, use):
    import mne, yasa
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    more = dict(eog_name="EOG E1-M2", emg_name="EMG chin") if "+" in use else {}
    return [("WAKE", "N1", "N2", "N3", "REM").index(s) for s in yasa.SleepStaging(raw, eeg_name=EEG[use[:2]], **more).predict().hypno]


def gssc(edf, use):
    import mne, torch
    from importlib_resources import files
    from gssc.infer import EEGInfer
    mne.set_log_level("ERROR")
    eeg, eog = (list(EEG.values()), ["HEOG"]) if "+" in use else ([EEG[use]], [])
    raw = mne.io.read_raw_edf(edf, preload=True, include=eeg + (["EOG E1-M2", "EOG E2-M2"] if eog else []))
    if eog:
        raw = mne.set_bipolar_reference(raw, "EOG E1-M2", "EOG E2-M2", ch_name="HEOG")
    net, context = (torch.load(str(files("gssc.nets").joinpath(n)), weights_only=False, map_location="cpu") for n in ("sig_net_v1.pt", "gru_net_v1.pt"))
    with contextlib.redirect_stdout(io.StringIO()):
        return EEGInfer(net=net, con_net=context, use_cuda=False).mne_infer(raw, eeg=eeg, eog=eog, eeg_drop=bool(eog), eog_drop=True)[0]


def night(edf, tool, use):
    warnings.filterwarnings("ignore")
    y, p = truth(edf), np.asarray(globals()[tool](edf, use), dtype=int)
    n = min(len(y), len(p))
    ok = (y[:n] >= 0) & (p[:n] >= 0) & (p[:n] < 5)
    c = np.zeros((5, 5))
    np.add.at(c, (y[:n][ok], p[:n][ok]), 1)
    return c


def scores(c):
    n, f1 = c.sum(), 2 * np.diag(c) / (c.sum(0) + c.sum(1))
    chance = (c.sum(0) * c.sum(1)).sum() / n ** 2
    return np.trace(c) / n, f1.mean(), (np.trace(c) / n - chance) / (1 - chance), f1


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("recordings", type=Path)
    a.add_argument("tool", choices=INPUTS)
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    edf = sorted(a.recordings.glob("SN???.edf"))
    print("tool,input,nights,epochs,acc,mf1,kappa,f1_W,f1_N1,f1_N2,f1_N3,f1_REM")
    for use in INPUTS[a.tool]:
        with get_context("spawn").Pool(a.jobs) as pool:
            c = sum(pool.imap(partial(night, tool=a.tool, use=use), edf))
        acc, mf1, kappa, f1 = scores(c)
        print(f"{a.tool},{use},{len(edf)},{int(c.sum())},{100 * acc:.1f},{100 * mf1:.1f},{kappa:.3f}," + ",".join(f"{100 * v:.1f}" for v in f1), flush=True)

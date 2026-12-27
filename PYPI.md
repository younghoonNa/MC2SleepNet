# MC2SleepNet

Automatic sleep stage classification (sleep staging) from **one EEG channel**. The pretrained model is inside the package: no PyTorch, no GPU, no internet connection needed after the installation.

```
pip install mc2sleepnet
mc2sleepnet night.edf
```

This finds the EEG channel, writes one stage (W, N1, N2, N3, REM) with its probabilities for every 30 s to `night.stages.csv`, and takes a few seconds per night.

```
mc2sleepnet night.edf --list                                # names of the channels
mc2sleepnet night.edf --channel C4 --ref A1                 # choose the channel yourself
mc2sleepnet night.edf --plot night.png                      # hypnogram, needs matplotlib: pip install "mc2sleepnet[plot]"
mc2sleepnet *.edf --out results                             # many nights
```

In Python:

```python
from mc2sleepnet import stage_edf, stage_array

night = stage_edf("night.edf", channel="C4", ref="A1")
night.stages            # ['W', 'W', 'N1', 'N2', ...]
night.probabilities     # array (epochs, 5): W, N1, N2, N3, REM

night = stage_array(x, fs)                                  # one signal in microvolts
```

## How good is it?

The model was trained on 13,092 nights of eight cohorts of the National Sleep Research Resource (NSRR). On their 4,499 test nights it reaches 80.9 to 90.1 % accuracy and 70.7 to 82.8 % macro-F1. The full table, the test splits and the training code are on [GitHub](https://github.com/younghoonNa/MC2SleepNet).

Try it without installing anything: [demo in the browser](https://huggingface.co/spaces/younghoonNa0223/MC2SleepNet).

## Good to know

- Trained on C4 or C3 against the opposite ear. Expect lower accuracy on other positions.
- A poor signal gives a poor hypnogram. If the result looks odd, try the other side.
- The training data are mostly middle-aged and older adults.
- EDF and continuous EDF+ files can be read; BDF cannot. Other formats: load the signal yourself and use `stage_array`.
- For research only, not a medical device. Licence: CC BY-NC 4.0.

## Citation

```bibtex
@article{na2025mc2sleepnet,
  title   = {MC2SleepNet: Multi-modal Cross-masking with Contrastive Learning for Sleep Stage Classification},
  author  = {Na, Younghoon and Ahn, Hyun Keun and Lee, Hyun-Kyung and Lee, Yoongeol and Oh, Seung Hun and Kim, Hongkwon and Lee, Jeong-Gun},
  journal = {arXiv preprint arXiv:2502.17470},
  year    = {2025}
}
```

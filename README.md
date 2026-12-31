# MC2SleepNet

[![arXiv](https://img.shields.io/badge/arXiv-2502.17470-b31b1b.svg)](https://arxiv.org/abs/2502.17470) [![Demo](https://img.shields.io/badge/Demo-try%20it%20in%20the%20browser-6a4ce2.svg)](https://huggingface.co/spaces/younghoonNa0223/MC2SleepNet) [![PyPI](https://img.shields.io/pypi/v/mc2sleepnet.svg)](https://pypi.org/project/mc2sleepnet/) [![Weights](https://img.shields.io/badge/Hugging%20Face-weights-ffcc4d.svg)](https://huggingface.co/younghoonNa0223/MC2SleepNet) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25677161-1f77b4.svg)](https://doi.org/10.5281/zenodo.25677161)

**Automatic sleep stage classification (sleep staging) from one EEG channel.** PyTorch code and trained weights for *MC2SleepNet: Multi-modal Cross-masking with Contrastive Learning for Sleep Stage Classification*, with scores on eight cohorts of the National Sleep Research Resource (NSRR).

- **One model trained on 13,092 nights of eight NSRR cohorts:** accuracy 80.9 to 90.1 %, macro-F1 70.7 to 82.8 % on 4,499 test nights.
- **SHHS visit 1:** accuracy 88.6 %, macro-F1 82.1 %, kappa 0.841 on 1,639 test nights, the same as in the paper.
- **New hospital, used as installed:** kappa 0.704 on the 151 nights of the open HMC database from one EEG channel. GSSC reaches 0.674, SleePyCo 0.658 and YASA 0.638 on the same channel ([table](#a-hospital-the-model-has-never-seen)).
- **[Try it in your browser](https://huggingface.co/spaces/younghoonNa0223/MC2SleepNet):** open an EDF file and get the hypnogram. Nothing to install, and the file stays on your computer.
- **`pip install mc2sleepnet`:** stages of a night with one command, without PyTorch.
- All preparation, splits and scoring are in this repository, so other models can be compared on the same nights.

![Model](assets/model.png)

A CNN reads the raw signal and a Transformer reads its spectrogram. Contrastive learning brings the two views of an epoch together, and cross-masking lets each view fill in the hidden epochs of the other over a window of 21 epochs (10.5 min).

> This is a new implementation, written from the paper in December 2026 because the original training code was lost. All scores below come from this code unless marked "paper".

## Results

ACC = accuracy, MF1 = macro-F1, κ = Cohen's kappa. All are pooled over the test epochs. Five stages: W, N1, N2, N3, REM.

### SHHS visit 1 (C4-A1, 5,463 nights, 1,639 for the test)

| Masking ratio | | ACC | MF1 | κ | W | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|---|---|---|---|
| 50 % | paper | 88.59 | 82.1 | 0.841 | 93.0 | 52.3 | 89.3 | 85.7 | 90.1 |
| 50 % | **this code** | **88.59** | **82.1** | **0.841** | 92.9 | 52.2 | 89.3 | 86.2 | 89.8 |
| 15 % | paper | 88.46 | 82.3 | 0.840 | 92.9 | 53.5 | 89.1 | 86.0 | 89.8 |
| 15 % | this code | 88.60 | 82.2 | 0.841 | 93.0 | 52.5 | 89.3 | 86.3 | 89.7 |

The masking ratio hardly matters: ten ratios from 0 to 85 % give 88.3 to 88.6 % accuracy and 81.9 to 82.2 % macro-F1, and 0 % (contrastive learning only) is as good as 50 %. We use 50 % as in the paper.

![Hypnograms of the most accurate, the median and the least accurate test night](assets/hypnograms.png)

> [!IMPORTANT]
> **93 % of the test nights reach at least 80 % accuracy.** Only 20 of the 1,639 nights stay below 60 %.
>
> **In most of these 20 nights the problem is the signal of this one channel, not the sleep.** With the same model, the other EEG channel of the same night (C3-A2) gives a median accuracy of **88 % instead of 49 %**.

The figure is made by `scripts/hypnograms.py`.

### Comparison with published models on SHHS visit 1

**Ranked by macro-F1, MC2SleepNet is still first when the newest studies, up to 2026, are included.** The table holds models that read one EEG channel and use the whole SHHS visit 1 cohort. The numbers are the ones printed in the papers.

| Rank | Model | Year | Nights | ACC | MF1 | κ |
|---|---|---|---|---|---|---|
| 1 | **MC2SleepNet, 15 % masking** ([paper](https://arxiv.org/abs/2502.17470)) | 2025 | 5,463 | 88.5 | **82.3** | 0.840 |
| 2 | **MC2SleepNet, 50 % masking** (paper and this code) | 2025 | 5,463 | 88.6 | 82.1 | 0.841 |
| 3 | [SleepFocalNet](https://doi.org/10.1007/s10044-025-01475-0), second setting | 2025 | 5,793 | 88.7 | 82.0 | 0.841 |
| 4 | [SleepFocalNet](https://doi.org/10.1007/s10044-025-01475-0), main setting | 2025 | 5,793 | **88.8** | 81.5 | **0.842** |
| 5 | [L-SeqSleepNet](https://github.com/pquochuy/l-seqsleepnet) | 2023 | 5,463 | 88.4 | 81.4 | 0.838 |
| 6 | [DistillSleep-T](https://doi.org/10.1093/sleep/zsaf240) | 2025 | 5,791 | 86.8 | 81.1 | 0.814 |
| 7 | [CoRe-Sleep](https://arxiv.org/abs/2304.06485), EEG only | 2024 | 5,791 | 88.2 | 80.8 | 0.834 |
| 8 | [SomnoNet](https://arxiv.org/abs/2406.19246) | 2026 | 5,793 | 88.0 | 80.7 | 0.831 |
| 8 | [SleePyCo](https://github.com/gist-ailab/SleePyCo) | 2024 | 5,793 | 87.9 | 80.7 | 0.830 |
| 8 | [XSleepNet](https://github.com/pquochuy/xsleepnet) | 2021 | 5,791 | 87.6 | 80.7 | 0.826 |
| 11 | [SleepMFormer](https://www.mdpi.com/2076-3425/16/1/95) | 2026 | 5,760 | 87.8 | 80.4 | 0.826 |
| 12 | [SleepTransformer](https://github.com/pquochuy/SleepTransformer) | 2022 | 5,791 | 87.7 | 80.1 | 0.828 |

To our knowledge, 82.3 % is the highest macro-F1 published for this setting (searched in December 2026). Studies on the selected subset of 329 SHHS participants are a different test and are not ranked here; they report up to 84.6 % ([LGFNet](https://arxiv.org/abs/2607.25197), 2026).

**The test nights can differ from paper to paper, so our split is part of this repository and can be reproduced night by night:**

- **SHHS visit 1:** [`splits/train_list.txt`](splits/train_list.txt) (3,724 nights), [`splits/eval_list.txt`](splits/eval_list.txt) (100) and [`splits/test_list.txt`](splits/test_list.txt) (1,639), read by `official()` in [`mc2sleepnet/data.py`](mc2sleepnet/data.py). `scripts/check_counts.py` checks your prepared data against these lists.
- **Other cohorts:** `share()` and `part()` in [`preprocess/nsrr.py`](preprocess/nsrr.py) compute the split from the number of each person, so everybody with the data gets the same test nights.

For a strict comparison with our scores, use these test nights.

### Benchmark on eight NSRR cohorts

ACC / MF1 / κ on the test nights of each cohort. No person is in more than one split.

| Cohort | Channel | Training nights | Test nights | Trained on SHHS visit 1 | Trained on the cohort itself | **One model, all eight cohorts** |
|---|---|---|---|---|---|---|
| SHHS visit 1 | C4-A1 | 3,724 | 1,639 | 88.6 / 82.1 / 0.841 | same model | 88.2 / 81.6 / 0.836 |
| SHHS visit 2 | C4-A1 | 1,789 | 774 | 89.2 / 81.8 / 0.847 | 90.7 / 82.9 / 0.868 | 90.1 / 82.4 / 0.860 |
| MrOS | C4-A1 | 2,766 | 732 | 84.7 / 71.3 / 0.771 | 88.8 / 78.7 / 0.833 | 88.6 / 77.8 / 0.829 |
| MESA | C4-M1 | 1,412 | 416 | 78.8 / 67.9 / 0.696 | 85.9 / 80.0 / 0.800 | 85.8 / 79.8 / 0.799 |
| WSC | C3-M2 | 1,773 | 533 | 80.7 / 71.3 / 0.709 | 87.0 / 79.3 / 0.798 | 85.8 / 78.0 / 0.780 |
| APPLES | C4-M1 | 774 | 211 | 75.8 / 64.2 / 0.651 | 81.5 / 70.4 / 0.731 | 80.9 / 70.7 / 0.721 |
| CFS | C4-M1 | 528 | 110 | 86.5 / 77.5 / 0.811 | 89.3 / 82.0 / 0.850 | 90.0 / 82.8 / 0.859 |
| SOF | C4-A1 | 326 | 84 | 86.8 / 76.3 / 0.812 | 86.1 / 75.0 / 0.802 | 89.0 / 79.8 / 0.844 |

- **The model trained on all eight cohorts is the one to start with.** It stays within 1.3 points of accuracy of the models trained on a single cohort, and it is better on the two small ones (CFS, SOF).
- A model trained only on SHHS visit 1 is 3 to 7 points less accurate than one trained on the cohort itself in five of the seven other cohorts.
- N1 is the weakest stage in seven of the eight cohorts. In APPLES it is N3, which makes up only 2.2 % of the test epochs.
- CFS and SOF have few test nights (110 and 84), so their scores are less certain.

F1 of each stage for the model trained on all eight cohorts, and mean ± SD over nights:

| Cohort | W | N1 | N2 | N3 | REM | ACC over nights | MF1 over nights |
|---|---|---|---|---|---|---|---|
| SHHS visit 1 | 92.6 | 51.5 | 88.9 | 85.3 | 89.9 | 88.2 ± 7.8 | 78.9 ± 10.8 |
| SHHS visit 2 | 95.2 | 50.5 | 89.9 | 85.4 | 90.7 | 90.0 ± 5.4 | 79.8 ± 8.6 |
| MrOS | 95.3 | 44.3 | 88.0 | 73.3 | 88.2 | 88.5 ± 5.5 | 73.9 ± 9.1 |
| MESA | 93.8 | 57.7 | 84.9 | 74.2 | 88.2 | 85.7 ± 8.9 | 75.6 ± 11.7 |
| WSC | 89.2 | 54.5 | 90.6 | 65.8 | 90.1 | 85.7 ± 6.8 | 74.7 ± 9.6 |
| APPLES | 90.3 | 51.4 | 85.1 | 38.8 | 88.0 | 80.9 ± 9.9 | 72.7 ± 9.3 |
| CFS | 95.7 | 53.0 | 88.3 | 86.3 | 90.9 | 90.0 ± 5.8 | 79.9 ± 9.8 |
| SOF | 96.2 | 44.7 | 86.6 | 81.3 | 90.5 | 88.9 ± 4.8 | 76.8 ± 8.3 |

More numbers, also for the other models and with the 21 predictions of an epoch added up: [`results/benchmark.csv`](results/benchmark.csv).

### A hospital the model has never seen

All 151 nights of the open [HMC sleep staging database](https://physionet.org/content/hmc-sleep-staging/1.1/) (Haaglanden Medisch Centrum, the Netherlands), scored with pretrained models as they are, from the same single channel (C4-M1). None of them was trained or tuned on HMC.

| Model | Trained on | ACC | MF1 | κ |
|---|---|---|---|---|
| **MC2SleepNet** (`pip install mc2sleepnet`) | eight NSRR cohorts, 13,092 nights | **77.8** | **72.4** | **0.704** |
| **MC2SleepNet**, SHHS checkpoint | SHHS, 3,724 nights | 76.4 | 69.8 | 0.687 |
| [GSSC](https://github.com/jshanna100/gssc) 0.0.9 | four datasets, 2,652 nights | 75.6 | 72.3 | 0.674 |
| [SleePyCo](https://github.com/gist-ailab/SleePyCo), SHHS checkpoint | SHHS | 74.7 | 68.1 | 0.658 |
| [YASA](https://github.com/raphaelvallat/yasa) 0.8.1 | seven NSRR cohorts, 3,163 nights | 72.7 | 66.9 | 0.638 |

- Kappa is 0.030 higher than that of GSSC (95 % interval 0.017 to 0.042); macro-F1 is level.
- C3-M2 instead of C4-M1 gives 78.6 / 73.4 / 0.714, with the same order of the installable tools.
- N1 is the weak stage (F1 33.5, GSSC 45.7), N3 a strong one (76.3, GSSC 65.7).

The data are open, so everybody can repeat this: [`scripts/hmc.py`](scripts/hmc.py). F1 of each stage, C3-M2, and GSSC and YASA with more channels: [`results/hmc.csv`](results/hmc.csv). SleePyCo got the input of our package; it needs nine epochs before it scores the first one.

## Score your own recording

```
pip install mc2sleepnet
mc2sleepnet night.edf
```

That is all: the pretrained model is inside the package (23 MB), and neither PyTorch nor a GPU is needed. The command finds the EEG channel and writes the stage and its probabilities for every 30 s to `night.stages.csv`, in a few seconds per night.

```
mc2sleepnet night.edf --list                      # names of the channels
mc2sleepnet night.edf --channel C4 --ref A1       # choose the channel yourself
mc2sleepnet night.edf --plot night.png            # hypnogram, needs matplotlib
mc2sleepnet *.edf --out results                   # many nights
```

```python
from mc2sleepnet import stage_edf, stage_array
night = stage_edf("night.edf")                    # night.stages, night.probabilities
night = stage_array(x, fs)                        # one signal in microvolts
```

- **Without installing anything:** the [demo page](https://huggingface.co/spaces/younghoonNa0223/MC2SleepNet) does the same in your browser.
- Leave out `--ref` if the channel is already a difference, such as `C4-A1` or `C3_M2`.
- The model was trained on C4 or C3 against the opposite ear. Expect lower accuracy on other positions.
- Your own checkpoint of `train.py` works too: `--weights runs/fine/best_mf1.pt` (needs PyTorch). Ours are on [Hugging Face](https://huggingface.co/younghoonNa0223/MC2SleepNet): `mc2sleepnet_eight_cohorts.pt` is the built-in model, `mc2sleepnet_shhs.pt` gives the SHHS numbers above.
- For research only, not a medical device.

## Installation for training and benchmarks

```
git clone https://github.com/younghoonNa/MC2SleepNet && cd MC2SleepNet
pip install -r requirements.txt
```

Tested with Python 3.11 and PyTorch 2.13; every step also runs with Python 3.9 and PyTorch 2.8. The pictures need `matplotlib` as well.

## Data

The recordings cannot be shared here. Request them from NSRR: [SHHS](https://sleepdata.org/datasets/shhs), [MrOS](https://sleepdata.org/datasets/mros), [MESA](https://sleepdata.org/datasets/mesa), [WSC](https://sleepdata.org/datasets/wsc), [APPLES](https://sleepdata.org/datasets/apples), [CFS](https://sleepdata.org/datasets/cfs), [SOF](https://sleepdata.org/datasets/sof).

**SHHS visit 1**

```
python preprocess/shhs.py --root /path/to/shhs --out data/shhs --workers 32   # 65 GB
python scripts/check_counts.py                                                # compare with the official lists
python -m mc2sleepnet.data --data data/shhs                                   # one array per split, 61 GB
```

The result has 5,463 nights and 5,457,206 epochs, as in the paper, and every night has the number of epochs of the official [SleepTransformer](https://github.com/pquochuy/SleepTransformer) lists (`splits/`): 3,724 nights for training, 100 for validation, 1,639 for the test.

**Other cohorts** (`mesa`, `mros`, `wsc`, `apples`, `sof`, `cfs`, `shhs2`)

```
python preprocess/nsrr.py mesa  --root /path/to/mesa --out data/mesa --workers 32
python preprocess/nsrr.py cfs   --root /path/to/cfs  --out data/cfs  --families /path/to/cfs-visit5-dataset.csv
python preprocess/nsrr.py shhs2 --root /path/to/shhs --out data/shhs2 --visit1 data/shhs
python -m mc2sleepnet.data --data data/mesa --half                            # the same for each cohort
```

All signals are resampled to 100 Hz and filtered at 0.3 to 40 Hz, long wake periods at both ends are cut, and N4 is joined with N3. People are assigned to 70 % training, 10 % validation and 20 % test by a hash of their number, so everybody with the data gets the same split. CFS is split by family, and SHHS visit 2 follows the split of visit 1.

## Training

Settings of the SHHS model above, on 4 GPUs (2.4 h on H200):

```
R="torchrun --nproc_per_node 4 train.py"
$R backbone --kind raw  --batch 32 --steps 60000 --patience 40 --out runs/raw
$R backbone --kind spec --batch 32 --steps 60000 --patience 40 --out runs/spec
$R pretrain --raw runs/raw --spec runs/spec --mask 0.5 --batch 8 --gather --steps 200000 --patience 60 --out runs/pre
$R finetune --init runs/pre --batch 8 --steps 60000 --patience 40 --out runs/fine
$R test     --init runs/fine
```

- **All eight cohorts (5.1 h):** use `--data data/shhs,data/mesa,data/mros,data/wsc,data/cfs,data/sof,data/apples,data/shhs2 --every 2000 --patience 20 --steps 250000` in each training step. Score one cohort with `$R test --init runs/fine --data data/mesa --name mesa`.
- **One GPU:** `python train.py ...` with `--batch 128` for the backbones and `--batch 32` without `--gather` for the other steps. We have not run SHHS this way.
- **Memory:** the training nights are kept on the GPU (45 GB for SHHS). Use `--store cpu` on smaller cards.
- `--batch` counts windows of 21 epochs on each GPU.

## How the scores are made

- **Epoch:** each window of 21 epochs gives one prediction for its centre epoch, as in the paper. The first and last 10 epochs of a night are therefore not scored. `test` also prints `all`, the 21 predictions of each epoch added up, which is up to 0.5 points more accurate.
- **Model:** the checkpoint with the best macro-F1 on the validation nights (`best_mf1.pt`). The checkpoints with the best accuracy (`best.pt`) and the lowest loss (`best_loss.pt`) are scored too.
- **Runs:** one run per model, seed 0.

**Choices the paper leaves open.** The temperature (0.07) and the augmentation ranges follow SleePyCo. Each backbone is first trained alone on single epochs. The model has 6.2 M parameters; the paper reports 5.76 M.

## Citation

```bibtex
@article{na2025mc2sleepnet,
  title   = {MC2SleepNet: Multi-modal Cross-masking with Contrastive Learning for Sleep Stage Classification},
  author  = {Na, Younghoon and Ahn, Hyun Keun and Lee, Hyun-Kyung and Lee, Yoongeol and Oh, Seung Hun and Kim, Hongkwon and Lee, Jeong-Gun},
  journal = {arXiv preprint arXiv:2502.17470},
  year    = {2025}
}
```

The code itself has the DOI [10.5281/zenodo.25677161](https://doi.org/10.5281/zenodo.25677161), which always leads to the newest version.

If you use the NSRR cohorts, please also cite [Zhang et al., JAMIA 2018](https://doi.org/10.1093/jamia/ocy064) and the references listed on the page of each dataset.

## Credits

- CNN layout and augmentations: [SleePyCo](https://github.com/gist-ailab/SleePyCo) (MIT).
- SHHS preparation and split: a Python port of the MATLAB code of Huy Phan's [SleepTransformer](https://github.com/pquochuy/SleepTransformer) and [XSleepNet](https://github.com/pquochuy/xsleepnet).
- `original/` holds the three model files of the first upload (April 2025), kept for reference. The new code does not use them.

## License

[CC BY-NC 4.0](LICENSE): free for research and other non-commercial use, with credit. Notices of the projects above are in [THIRD_PARTY.md](THIRD_PARTY.md).

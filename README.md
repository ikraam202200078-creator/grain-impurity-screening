# Impurity screening and quality grading of wheat, maize, sorghum and rice kernels with frozen Swin Transformer features

Code, split files and summary results for the article *Impurity Screening and Quality Grading of Wheat, Maize, Sorghum
and Rice Kernels with Frozen Swin Transformer Features* (submitted to *Agronomy*).

## Contents

| Folder | Content |
|---|---|
| `code/` | all scripts used for the experiments, the statistics and the figures (`code/lib/`: shared helpers) |
| `splits/` | manifests with every split used: `split` (metadata groups), `csplit` (capture-day split of the article), `csplit_r1`, `csplit_r2` (two further capture-day splits), `tsplit` (official GrainSet-tiny split), `cday`/`photo` (capture day and photograph of each image) |
| `results/` | summary results from which every number of the article is computed (`R2.json`, `R4.json`, `R4_extra.json`, `R4_q5.json`, `R4_cmp.json`, audits, timing, backbone cost) |
| `figures/` | Figures 1-11 (PNG and PDF) |

The per-run files (predictions, detector scores, 384-d embeddings and training logs of every run; about 2.2 GB) are
archived separately on Zenodo (link below), because they exceed GitHub's size limits.

## Data

GrainSet and GrainSet-tiny (Fan et al., *Scientific Data*, 2023) are available on Figshare under CC BY 4.0. Place the
images so that the relative paths in `splits/manifest_*.csv` resolve below `<GRAIN_OLD>/data/`, copy the manifests to
`<GRAIN_OLD>/data/`, and set the environment variable `GRAIN_OLD` (and `GRAIN_REV2`, which may point to the same folder);
both default to `./grainset`.

## Environment

Python 3.12 on CPU: `pip install -r requirements.txt`.

## Reproduction (CPU only)

1. Splits: `capture_split.py`, `tiny_official_split.py`, `split_repeats.py`, `tiny_split_repeats.py`
   (the resulting columns are already contained in `splits/`).
2. Features: `extract2.py <dataset> <backbone> raw` for every dataset and backbone; `q_extract.sh` for the control images.
3. Runs: `q_full.sh`, `q1.sh` ... `q5.sh` (sequential; each run writes `results/<run>/seed*.npz`).
4. Numbers: `report2.py`, `holm_se.py`, `report4.py`, `report4_extra.py`, `report_q5.py`, `ensemble_check.py`, `backbone_cost.py`, `timing.py`.
5. Figures: `figs_static.py`, `figs4.py`, `figs_detect_all.py`, `figs_detect_v2.py`.
6. Check: `verify_tables4.py` recomputes the manuscript values directly from the per-run files.

| File | Purpose |
|---|---|
| `code/c2.py` | paths and manifest helpers (set GRAIN_OLD / GRAIN_REV2, see README) |
| `code/capture_split_fn.py` | capture-day split function |
| `code/capture_split.py` | photo-leakage audit and capture-day split (complete subsets) |
| `code/tiny_official_split.py` | official GrainSet-tiny split with a capture-day validation hold-out |
| `code/split_repeats.py` | two further capture-day splits of the complete subsets |
| `code/tiny_split_repeats.py` | two further capture-day splits of GrainSet-tiny |
| `code/extract2.py` | frozen feature extraction (all backbones; raw and low-resolution images) |
| `code/ctrl_prepare.py` | features of background-masked, grey-world and greyscale images |
| `code/heads2.py` | trainable head (CBAM, channel attention), class-balanced loss, training |
| `code/run2.py` | trains heads and Deep SVDD gates; scores test and foreign-cereal sets |
| `code/finetune2.py` | last-stage fine-tuning and the converged linear reference |
| `code/sharp.py` | size and sharpness descriptors |
| `code/an2.py` | metrics: two-stage rule, distance detectors, false-alarm operating points, cluster bootstrap |
| `code/holm_se.py` | p-values from the bootstrap SE and Holm-Bonferroni adjustment |
| `code/report2.py` | numbers of the complete subsets (results/R2.json) |
| `code/report4.py` | four-cereal numbers (results/R4.json) |
| `code/report4_extra.py` | joint screening, leave-one-cereal-out selection, per-foreign-cereal detection (results/R4_extra.json) |
| `code/report_q5.py` | repeated GrainSet-tiny splits and 16-epoch check (results/R4_q5.json) |
| `code/ensemble_check.py` | eight-class accuracy and Macro-F1 of the complete subsets for the comparison with the values reported by the GrainSet authors, and a check of seed and backbone ensembles (results/R4_cmp.json; reads the per-run files on Zenodo) |
| `code/ablation_report.py` | head ablation summary |
| `code/backbone_cost.py` | parameters and GMACs of every backbone |
| `code/timing.py` | CPU timing of the complete pipeline |
| `code/figs_static.py` | Figures 1-2 |
| `code/figs_results.py` | figure helpers |
| `code/figs4.py` | Figures 3-6 and 11 |
| `code/figs_detect_all.py` | detection sweeps (results/fa_sweep_tiny.json) |
| `code/figs_detect_v2.py` | Figures 7-8 |
| `code/verify_tables4.py` | independent recomputation of the manuscript values from the per-run files |
| `code/q_full.sh` | run queue: complete subsets |
| `code/q_extract.sh` | run queue: control-image features |
| `code/q1.sh` | run queue 1 |
| `code/q2.sh` | run queue 2 (GrainSet-tiny backbones, controls, losses, fine-tuning) |
| `code/q3.sh` | run queue 3 (head ablation, complete subsets) |
| `code/q4.sh` | run queue 4 (four cereals: official split, ablation) |
| `code/q5.sh` | run queue 5 (repeated GrainSet-tiny splits, 16-epoch check) |

## Note on AI assistance

The code was written with the assistance of Claude (Anthropic), as declared in Section 3.8 of the article; all
results were produced by running this code on the public GrainSet data.

## Citation

Please cite the article (details will be added on publication) and the GrainSet dataset.

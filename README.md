# grain-impurity-screening
Code for "Impurity Screening and Grading of Cereal Kernels…" Select Public.
# Grain Impurity Screening

Code for the paper: *Impurity Screening and Grading of Cereal Kernels Using
Frozen Vision Transformers and a Grain-Manifold Anomaly Gate* (Asghar et al.).

## Data
Download GrainSet from Figshare: https://doi.org/10.1038/s41597-023-02660-8

## Installation
pip install -r requirements.txt

## How to run
1. python extract_features.py --data_dir path/to/GrainSet
2. python train_heads.py --species rice
3. python impurity_screen.py --species rice
4. python statistics.py

## Contents
- splits/    : train/validation/test split files
- results/   : per-seed predictions
- scripts/   : all experiment code

## License
MIT

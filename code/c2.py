"""Paths and helpers of the four-cereal paper. Images and cached features of the earlier experiments are read
in place (read only); everything new (manifests, features, results, figures, manuscript) is written under the
project folder. Override the data locations with the environment variables GRAIN_OLD and GRAIN_REV2."""
import os, sys, csv
OLD = os.environ.get('GRAIN_OLD', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'grainset'))
REV2 = os.environ.get('GRAIN_REV2', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'grainset'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib'))   # copies of the first-revision helpers
import common  # noqa: E402  (old helpers: load_image, to_tensor_array, CLASS_ORDER ...)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
IMG = os.path.join(OLD, 'data')            # GrainSet images (read only)
OLD_FEAT = os.path.join(OLD, 'features')   # cached features of the first revision (read only)
OLD_RES = os.path.join(OLD, 'results')     # saved per-seed predictions of the first revision (read only)
DATA = os.path.join(ROOT, 'data')
FEAT = os.path.join(ROOT, 'features')
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
for d in (DATA, FEAT, RES, FIG):
    os.makedirs(d, exist_ok=True)
IM = 7


def feat_dir(tag):
    """directory that holds the feature files of <tag> (new first, then old)."""
    for d in (FEAT, os.path.join(REV2, 'features'), OLD_FEAT):
        if os.path.exists(os.path.join(d, f'{tag}_idx.npy')):
            return d
    raise FileNotFoundError(tag)


def read_manifest(name):
    """revision2 manifests (extra split columns) take precedence over the old ones."""
    for d in (DATA, os.path.join(REV2, 'data'), os.path.join(OLD, 'data')):
        p = os.path.join(d, f'manifest_{name}.csv')
        if os.path.exists(p):
            with open(p, newline='', encoding='utf-8') as f:
                return list(csv.DictReader(f))
    raise FileNotFoundError(name)


def write_manifest(name, rows):
    with open(os.path.join(DATA, f'manifest_{name}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

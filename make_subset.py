"""Training subset (6,000 grouped-split training images, class-stratified) plus all validation and
test images, used for the background-masked / colour-normalised control at full scale."""
import sys, os, numpy as np
from sklearn.model_selection import train_test_split
from common import DATA, read_manifest
sp = sys.argv[1]
rows = read_manifest(f'{sp}_full')
y = np.array([int(r['label']) for r in rows]); s = np.array([r['split'] for r in rows])
tr = np.where(s == 'train')[0]
sub, _ = train_test_split(tr, train_size=6000, stratify=y[tr], random_state=0)
idx = np.sort(np.concatenate([sub, np.where(s != 'train')[0]]))
np.save(os.path.join(DATA, f'subset_{sp}_full.npy'), idx)
print(sp, 'subset', len(idx), 'train part', len(sub))

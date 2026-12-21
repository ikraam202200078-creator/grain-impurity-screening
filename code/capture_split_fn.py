import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def day_split_seed(y, day, seed):
    _, gid = np.unique(day, return_inverse=True)
    folds = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, gid)):
        folds[te] = k
    return np.where(folds == 0, 'test', np.where(folds == 1, 'val', 'train'))

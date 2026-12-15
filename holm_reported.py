"""Holm-Bonferroni correction over the family of paired Macro-F1 comparisons reported with 95%
cluster-bootstrap CIs. For comparisons from the original runs (no stored bootstrap
distributions on this machine) the two-sided p-value is approximated from the reported CI with a
normal approximation: SE = (hi - lo) / (2 * 1.96), z = diff / SE. Revision comparisons, whose
bootstrap distributions are available, use the bootstrap p-value directly (added by
revision_summary.py, which imports FAMILY and holm)."""
import json, os, sys
import numpy as np
from scipy.stats import norm

FAMILY = [
    # (label, diff, lo, hi, source)
    # wheat and maize: the validation-selected comparator is Swin-T, so those rows equal 'Hybrid - Swin-T'
    ('Hybrid - best single (val.), sorghum', 5.0, 1.6, 8.3, 'Table III'),
    ('Hybrid - best single (val.), rice', 1.2, -7.6, 9.9, 'Table III'),
    ('Hybrid - Swin-T, wheat', -0.5, -3.0, 1.7, 'Table III'),
    ('Hybrid - Swin-T, maize', -6.6, -13.1, -0.1, 'Table III'),
    ('Hybrid - Swin-T, sorghum', -0.1, -1.6, 1.3, 'Table III'),
    ('Hybrid - Swin-T, rice', 1.6, -4.3, 7.4, 'Table III'),
    ('Hybrid - concatenation, wheat', 2.5, -0.1, 5.8, 'Table III'),
    ('Hybrid - concatenation, maize', 6.8, 0.6, 13.5, 'Table III'),
    ('Hybrid - concatenation, sorghum', 2.3, 1.3, 3.3, 'Table III'),
    ('Hybrid - concatenation, rice', 0.8, -3.1, 5.8, 'Table III'),
    ('Hybrid - best of six (val.), wheat', 0.7, -2.4, 3.7, 'Sec. IV-A'),
    ('Hybrid - best of six (val.), maize', -8.5, -15.4, -1.6, 'Sec. IV-A'),
    ('Hybrid - best of six (val.), rice', -1.0, -7.7, 6.2, 'Sec. IV-A'),
    ('CB + cRT - CE, wheat', -2.1, -5.4, 0.5, 'Table IV'),
    ('CB + cRT - CE, maize', 14.8, 3.9, 24.0, 'Table IV'),
    ('CB + cRT - CE, sorghum', -0.7, -2.2, 0.8, 'Table IV'),
    ('CB + cRT - CE, rice', -3.7, -9.3, 3.0, 'Table IV'),
    ('Full maize: hybrid - Swin-T', 0.4, -0.3, 1.2, 'Table XV'),
    ('Full rice: hybrid - Swin-T', 0.5, -0.2, 1.2, 'Table XV'),
    ('Full maize: hybrid - ConvNeXt-T', 2.2, 1.5, 3.0, 'Table XV'),
    ('Full rice: hybrid - ConvNeXt-T', 2.1, 1.4, 2.9, 'Table XV'),
    ('Full maize: CB + cRT - CE', -0.9, -1.5, -0.4, 'Table XV'),
    ('Full rice: CB + cRT - CE', 0.2, -0.3, 0.7, 'Table XV'),
]


def p_from_ci(d, lo, hi):
    se = (hi - lo) / (2 * 1.96)
    return float(2 * (1 - norm.cdf(abs(d) / se)))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


if __name__ == '__main__':
    ps = [p_from_ci(d, lo, hi) for _, d, lo, hi, _ in FAMILY]
    adj = holm(ps)
    for (lab, d, lo, hi, src), p, a in zip(FAMILY, ps, adj):
        print(f'{lab:45s} {d:+5.1f} [{lo:+.1f},{hi:+.1f}] p={p:.4f} holm={a:.4f} {"*" if a < 0.05 else ""}')

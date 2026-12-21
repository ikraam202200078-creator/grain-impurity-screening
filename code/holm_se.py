"""Holm-Bonferroni with p-values from the bootstrap standard error.
The percentile p-value of a 2,000-resample bootstrap cannot fall below 2/2001, so over a family of 70 comparisons the
Holm adjustment could never reach 0.05. The p-value is therefore taken from the bootstrap standard error (estimated
from the 95% percentile interval, SE = (hi - lo) / 3.92) with a normal approximation, p = 2 Phi(-|d| / SE).
The percentile p-value is kept as p_perc. Updates results/R2.json in place."""
import os, json
from scipy.stats import norm
from c2 import RES
from an2 import holm

f = os.path.join(RES, 'R2.json'); R = json.load(open(f))
H = R['holm']
for h in H:
    if 'p_perc' not in h:
        h['p_perc'] = h['p']
    se = max((h['hi'] - h['lo']) / 3.92, 1e-9)
    h['p'] = float(2 * norm.sf(abs(h['diff']) / se))
adj = holm([h['p'] for h in H])
for h, a in zip(H, adj):
    h['p_holm'] = float(a)
json.dump(R, open(f, 'w'), indent=1, default=float)
n = sum(h['p_holm'] < 0.05 for h in H)
print(f'{len(H)} comparisons, {n} significant after Holm')
for h in H:
    if h['p_holm'] < 0.05:
        print(f"  {h['label']:62s} {h['diff']:+7.2f} [{h['lo']:+.2f},{h['hi']:+.2f}] p={h['p']:.2e} holm={h['p_holm']:.4f}")

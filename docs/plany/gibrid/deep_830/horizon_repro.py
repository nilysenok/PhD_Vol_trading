"""Reproduce the archived horizon bug without relying on mutable model code."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
rows=[]
for tag,yr in [('full',2016),('T2019',2018)]:
    first=np.load(ROOT/f'early_828/evaluate_{tag}_{yr}_1.npz')['L_J']
    for h in (1,5,22):
        canonical=np.load(ROOT/f'early_828/evaluate_{tag}_{yr}_{h}.npz')['L_J']
        archived=np.load(ROOT/f'early_830/issue_{tag}_{yr}_{h}.npz')['f']
        np.testing.assert_array_equal(archived,first)
        different=int(np.count_nonzero(canonical!=archived))
        assert different==(0 if h==1 else canonical.size)
        rows.append(dict(branch=tag,h=h,different=different,
                         max_relative_difference=float(abs(canonical/archived-1).max())))
Path(__file__).with_name('horizon_repro.json').write_text(json.dumps(dict(
    invalid_attempt_reproduced=True,rows=rows),indent=2)+'\n')
print('REPRODUCED: archived830 incorrectly uses h1 anchor at h5/h22')

"""Synthetic overnight path with censoring of current day and future."""
import numpy as np
from checkday3 import tape,verify
import detail3


def sample():
    d = tape()
    d['hour_c'] = d['c'][:,None,:].repeat(9,1)
    rng = np.random.default_rng(166)
    d['hour_o'] = d['hour_c']*rng.uniform(.93,1.08,d['hour_c'].shape)
    d['hour_c'][20:30,8,1:3] = np.nan
    d['hour_o'][106:110,0,0:4] = np.nan
    return d


def check(n,d):
    verify(n,d)
    expected = detail3.twice(n,d)
    for i in (12,13,22,44,106,109,139):
        clip = {k:v[:i+1].copy() for k,v in d.items()}
        for k in ('hour_c','hour_o','hh','c'):
            clip[k][-1] = np.nan
        for k in ('k','fresh','passed'):
            clip[k][-1] = False
        for group,reference in zip(detail3.twice(n,clip),expected):
            for k,v in group.items():
                np.testing.assert_array_equal(v,reference[k][:i+1])
    return expected

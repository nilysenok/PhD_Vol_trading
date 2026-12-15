"""Numerical assertions against the unrounded tables used in the series reports."""
from pathlib import Path
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'


def number(x):
    return f'{x:.6f}'.replace('.',',')


@pytest.mark.parametrize('first',[522,525,528,531,534,537,540,543,546,549,552,555,561,564,567,570,573,576,579,582,585,588])
def test_summary(first):
    intro = (ROOT/f'SVODKA_{first}_{first+2}.md').read_text()
    report = (ROOT/f'OTCHET_krugi_{first}_{first+2}.md').read_text()
    assert intro.strip() in report
    assert max(map(len,report.splitlines()))<=60
    scores = pd.concat([pd.read_csv(ROOT/f'krug_{i}/REZ.csv',float_precision='round_trip')
                        for i in range(first,first+3)],ignore_index=True)
    for period in ('full','T2019'):
        for h in (1,5,22):
            rows = scores[scores.period.eq(period)&scores.h.eq(h)]
            assert len(rows)==9
            best = rows.loc[rows.m17.idxmin()]
            assert number(best.m17) in intro and best.pravilo in intro
    anchor = pd.read_csv(ROOT/'krug_152/REZ.csv',float_precision='round_trip')
    ref = anchor[anchor.pravilo.eq('H152_P22')&anchor.h.eq(22)].set_index('period').m17
    rule = f'H{first+2}_P63'
    q = scores[scores.pravilo.eq(rule)&scores.h.eq(22)].set_index('period').m17
    assert number(q.T2019-ref.T2019) in intro
    assert number(ref.full-q.full) in intro
    if first==525:
        assert 'Ранний критерий прошёл H525_P22 на h5 и h22.' in intro
        early = pd.read_csv(ROOT/'early_525/validation.csv')
        for h in (5,22):
            for _,b in early[early.k.eq(22)&early.h.eq(h)].groupby('branch'):
                win = b.model<b.control
                outer = b.block.str.len().eq(4)
                assert win[outer].all() and win[~outer].mean()>.5

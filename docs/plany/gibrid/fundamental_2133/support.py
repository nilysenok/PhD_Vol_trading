"""Training support for a common high state. Counts transitions, never forecast losses."""
import sys
import numpy as np
import pandas as pd
from .inputs import HERE, settlement, bank
from . import verify_support
from ..waves_1634 import screen


def count(hist, end):
    calendar = np.unique(np.concatenate([d for d,_ in hist]))
    days = calendar[(calendar >= np.datetime64("2014-10-01")) & (calendar <= end)]
    actual = np.zeros((len(days),17))
    current = np.zeros_like(actual)
    for i,(d,y) in enumerate(hist):
        assert (np.diff(d)>np.timedelta64(0,'D')).all() and d[-1]<=end
        at = d.searchsorted(days)
        valid = (at<len(d)) & (d[at.clip(max=len(d)-1)]==days)
        actual[valid,i] = y[at[valid]]
        for k,pos in enumerate(at):
            if pos>=66:
                win = y[pos-66:pos]
                if (win>0).any():
                    current[k,i] = win[win>0].mean()
    out = dict(days=len(days),gaps=0,starts=0,right=0,low_low=0,low_high=0,max_age=0)
    cuts = (1,2,5,22)
    for cut in cuts:
        out['keep'+str(cut)] = out['exit'+str(cut)] = 0
    base = None
    age = None
    for k,row in enumerate(actual):
        positive = row>0
        if positive.sum()<9 or (current[k]<=0).any():
            age = base = None
            out['gaps'] += 1
            continue
        if not age:
            base = current[k]
        threshold = (1. if age else 2.) + 1.e-10
        on = bool(np.median(row[positive]/base[positive])>threshold)
        if age:
            code = str(max(cut for cut in cuts if age>=cut))
            out[('keep' if on else 'exit')+code] += 1
        elif age == 0:
            out['low_high' if on else 'low_low'] += 1
        out['starts'] += int(on and not age)
        age = (age or 0)+1 if on else 0
        out['max_age'] = max(out['max_age'],age)
    out['right'] = int(bool(age))
    return out


def run(write):
    for name in ('PROCESS.md','support.py','verify_support.py'):
        bank.ref.frozen(HERE/name)
    rows = []
    for branch, last in [('full',2015),('T2019',2017)]:
        for period in pd.period_range('2014Q4',str(last)+'Q4',freq='Q'):
            end = np.datetime64(str(period.end_time.date()))
            def past(alt):
                return [(d[d<=end], y[d<=end]) for d,y in settlement.history(branch,alt)]
            stats = count(past(False),end)
            independent = verify_support.verify(past(True),end)
            assert stats == independent, (branch,period,stats,independent)
            assert stats['gaps'] == 0
            pairs = sum(n for k,n in stats.items() if k.startswith(('low_','keep','exit')))
            exits = sum(n for k,n in stats.items() if k.startswith('exit'))
            assert pairs==stats['days']-1 and exits+stats['right']==stats['starts']
            rows.append(dict(branch=branch,cut=str(period),**stats))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    screen.save(HERE/'support.csv',df,write)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))

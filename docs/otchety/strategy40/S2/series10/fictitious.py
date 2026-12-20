"""Artificial examples only. Check novelty, known time, pressure, and denied orders."""
import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from math import fsum
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from science.sources.conditional import (Opportunity,BASE,RAW,QUAD,DELTA,QDELTA,CLOCK,evaluate)


def make(case):
    assert case in ('copy','product','external','late','too_small')
    # One common date shock. Synthetic panels only, no empirical distributions.
    f=np.random.default_rng(418).choice([-1.,1.],size=97)
    minute=timedelta(minutes=1)
    for d in range(96):
        now=datetime(2017,1,1,12,tzinfo=CLOCK)+timedelta(days=d)
        for j in range(17):
            x=float(j-8)/4
            y=float(((j+3*d)%17)-8)/4
            z=dict(copy=2*x-3*y,product=x*y,external=f[d+1],late=f[d],
                   too_small=f[d+1])[case]
            payoff=dict(copy=12*x,product=30*x*y,external=35*f[d+1],late=35*f[d+1],
                        too_small=4*f[d+1])[case]
            filled=(3*j+d)%11!=0
            end=now+timedelta(days=4,minutes=1)
            yield Opportunity('J'+str(j),(x,y),(z,),now-2*minute,now-6*minute,
                              now-minute,now,now+minute if filled else None,
                              end if filled else None,end+minute if filled else now+minute,
                              payoff if filled else 0.,14.,14. if filled else 0.)


def run(case):
    return evaluate(make(case),penalty=.1,quadratic=True)


def report(case):
    r=run(case)
    pairs=r['comparisons']
    rows=r['scored']
    decisions={}
    for key in r['models']:
        v=[actions[key] for _,actions in rows]
        decisions[key]=dict(net=fsum(a.net for a in v),filled=sum(a.filled for a in v),
                            ordered=sum(a.order for a in v))
    table={}
    for k,b in r['pairs']:
        g=pairs[k,b]['total']
        assert np.isclose(g['net_delta'],g['added_net']-g['dropped_net'])
        table[k+' vs '+b]=dict(gain=g['net_delta'],mse_gain=g['base_mse']-g['new_mse'],
                               changed=g['fills_changed'])
    return dict(training_skips=sum(f['skipped'] for f in r['folds']),n=len(rows),
                days=len(set(x.day for x,_ in rows)),decisions=decisions,pairs=table)


if __name__=='__main__':
    cases=['copy','product','external','late','too_small']
    print(json.dumps({c:report(c) for c in cases},indent=2,sort_keys=True))

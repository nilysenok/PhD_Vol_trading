"""K568. Match historical turnover conditional on intraday movement ranks."""
from functools import partial, lru_cache
import subprocess
import sys
import numpy as np
import pandas as pd

from . import match565 as spec, krug564_566 as runner, flow530
from .krug564_566 import ROOT, KEY, EXTRA, day, mass
from .round_batch import guard

FEATURES = [*mass.FEATURES,*spec.COLUMNS]
fit = partial(runner.fit,spec=spec)
adjust = partial(runner.adjust,spec=spec)


preflight = runner.preflight


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    refs = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    refs = refs[refs.source_id=='S02'].set_index(['block','ticker'])
    expected = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    candles = {t:flow530.read(t,end,refs) for t in x.ticker.unique()}
    for t,b in candles.items():
        rec = expected.loc[(end,t)]
        if len(b)!=rec.rows or flow530.day.audit.digest(b)!=rec.sha256:
            raise ValueError(('S02 changed',end,t))
    prev = runner.lag(x[KEY],candles,spec)
    x = x.join(prev,validate='one_to_one')
    if not np.isfinite(x.loc[x.B.notna(),spec.COLUMNS]).all(axis=None):
        raise ValueError('incomplete lagged features')
    z = z.merge(x[KEY+spec.COLUMNS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(564,check or all_cuts,565)
    preflight()
    if all_cuts:
        decision = ROOT/'early_565/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_565').mkdir(exist_ok=True)
        day.save(ROOT/'deep_565/COEF.csv',runner.coefficients(True,565,trained).to_csv(index=False),check)
    else:
        runner.early(check,565,trained,prepare,spec)

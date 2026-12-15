"""K572. Personal loadings on local diffusion."""
from functools import partial, lru_cache
import subprocess
import sys
import numpy as np
import pandas as pd

from . import local569 as spec, krug564_566 as runner
from .krug564_566 import ROOT, KEY, EXTRA, day, mass
from .round_batch import guard

FEATURES = [*mass.FEATURES,*spec.COLUMNS]
fit = partial(runner.fit,spec=spec)
adjust = partial(runner.adjust,spec=spec)


def preflight():
    runner.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_local569.py'],check=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw = mass.audit.matrix(end)
    refs = pd.read_csv(mass.audit.OUT/'sources.csv').set_index(['end','ticker'])
    for name,g in raw.groupby('ticker'):
        if mass.audit.digest(g)!=refs.loc[(end,name),'source_sha']:
            raise ValueError('A558 changed')
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    prev = spec.features(raw).groupby(raw.ticker).shift(1)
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
    guard(567,check or all_cuts,569)
    preflight()
    if all_cuts:
        decision = ROOT/'early_569/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_569').mkdir(exist_ok=True)
        day.save(ROOT/'deep_569/COEF.csv',runner.coefficients(True,569,trained).to_csv(index=False),check)
    else:
        runner.early(check,569,trained,prepare,spec)

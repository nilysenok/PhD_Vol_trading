"""K570. Stability of profile responses."""
from functools import partial, lru_cache
import subprocess
import sys
import pandas as pd

from . import block567 as spec, krug564_566 as runner
from .krug564_566 import ROOT, EXTRA, day, mass
from .round_batch import guard
from .episodes566 import prepare
from .krug564_566 import warmup, execute

FEATURES = [*mass.FEATURES,*spec.COLUMNS]
fit = partial(runner.fit,spec=spec)
adjust = partial(runner.adjust,spec=spec)


def preflight():
    from . import reentry568
    reentry568.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_local569.py'],check=True)
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_block567.py'],check=True)




@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(567,check or all_cuts,567)
    preflight()
    if all_cuts:
        decision = ROOT/'early_567/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_567').mkdir(exist_ok=True)
        day.save(ROOT/'deep_567/COEF.csv',runner.coefficients(True,567,trained).to_csv(index=False),check)
    else:
        runner.early(check,567,trained,prepare,spec)

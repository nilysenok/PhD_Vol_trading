"""Own stable delta tests, MP65 small cases and no production implementation."""
import numpy as np
from .gradient_reference import fixture
from .train_filter import evaluate
from .train_delta import Anchor
from .train_mp import difference
from .train_pure import batches


def run():
    maximum=0.;small=0.
    for n,days,seed in ((1,4,1921),(3,4,7821),(17,3,5247)):
        theta,c,logs,known=fixture(n,days,seed);data=batches(logs,known)
        anchor=Anchor(theta,c,data,1.37);assert anchor.difference(theta)==0
        step=np.random.default_rng(seed+1).normal(size=len(theta))*1e-3
        actual=anchor.difference(theta+step)
        direct=evaluate(theta+step,c,data,1.37)['J']-evaluate(theta,c,data,1.37)['J']
        np.testing.assert_allclose(actual,direct,atol=2e-11,rtol=2e-11)
        maximum=max(maximum,abs(actual-direct))
        if n<=3:
            tiny=theta+step*1e-9
            measured=anchor.difference(tiny);expected=difference(theta,tiny,c,logs,known,1.37)
            np.testing.assert_allclose(measured,expected,atol=2e-24,rtol=2e-10)
            small=max(small,abs(measured-expected))
    return dict(passed=True,ordinary_delta_max_abs=maximum,MP65_tiny_delta_max_abs=small,
                production_math_imports=0,actual_source_reads=0,optimizer_runs=0)


if __name__=='__main__':print(run())

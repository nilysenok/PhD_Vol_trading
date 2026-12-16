"""Canonical Decimal40 precision/ambient-context regression; artificial arrays only."""
from pathlib import Path
from decimal import localcontext,ROUND_DOWN,Decimal
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import ordinary839 as solver,codec839 as codec
rng=np.random.default_rng(108394);x=rng.uniform(-1,1,(50,7));r=rng.lognormal(0,.3,50);w=np.full(50,.2);pen=np.full(7,22/17)
b,c=solver.solve(x,r,w,pen);encoded=codec.encode(b)
with localcontext() as ambient:
    ambient.prec=13;ambient.rounding=ROUND_DOWN;ambient.capitals=0
    other,cert=solver.solve(x,r,w,pen);second=codec.encode(other)
np.testing.assert_array_equal(b,other)
for key in encoded:np.testing.assert_array_equal(encoded[key],second[key])
for payload in [dict(encoded,beta_decimal_precision=np.array(39)),dict(encoded,beta_decimal=np.array(['NaN']*7)),dict(encoded,beta_decimal=np.array(['0.1234567890123456789012345678901234567890123']*7))]:
    try:codec.decode(payload)
    except (ValueError,AssertionError):pass
    else:raise AssertionError('invalid canonical beta accepted')
exact=codec.decode(encoded);np.testing.assert_array_equal(exact,b)
assert solver.moments(np.ones((1,1)),np.ones(1),np.ones(1),np.ones(1),np.array([Decimal(-2000)],object)) is None
print('PASS Decimal40 ambient rounding/capitals independence, exact codec, invalid precision/nonfinite/digits, overflow reject')

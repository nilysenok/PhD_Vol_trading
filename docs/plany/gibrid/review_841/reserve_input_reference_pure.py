"""Pure integrated reference schema/identity tests; no historical inputs."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json,numpy as np
from . import reserve_input_reference as R,reserve_primary_math_parity as F

def check():
    captured=[];original=F.P.prepare
    def capture(*args,**kwargs):
        value=original(*args,**kwargs);captured.append((args,value));return value
    with patch.object(F.P,'prepare',capture):F.check()
    args,primary=captured[0];reference=R.prepare(*args)
    for key in ('counts','updates','shapes','active','selected','take','policy','rank','potential'):np.testing.assert_array_equal(reference[key],primary[key])
    maximum=0.
    for key in ('XA','Xq','source_u','full_spectrum','reference','tau','nuisance_A','residual_level','nuisance_L','residual_shape','preconditioner_cholesky'):
        difference=float(np.max(abs(reference[key]-primary[key]),initial=0));maximum=max(maximum,difference)
        np.testing.assert_allclose(reference[key],primary[key],rtol=1e-11,atol=1e-11)
    for key,value in reference['geometry'].items():
        if np.asarray(value).dtype.kind in ('U','S','M','i','b'):np.testing.assert_array_equal(value,primary['geometry'][key])
        else:np.testing.assert_allclose(value,primary['geometry'][key],rtol=1e-11,atol=1e-11)
    for g in (primary['geometry'],reference['geometry']):
        cc,q,u=R.transform(g,args[8][args[0]==args[0][0]][:1],args[9][args[0]==args[0][0]][:1]);assert q.shape==(1,15) and cc.shape==(1,4) and u.shape==(1,)
    empty=R.transform(reference['geometry'],np.empty((0,2)),np.empty((0,4)))
    assert tuple(a.shape for a in empty)==((0,4),(0,15),(0,))
    return dict(passed=True,empty_query_widths_verified=True,pure_only=True,reference_schema_matches=True,active_names=9,historical_reads=0,optimizers=0,maximum_spec_difference=maximum)
if __name__=='__main__':print(check())

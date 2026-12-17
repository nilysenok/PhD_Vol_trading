"""Independent model helper equality on pure fixtures; no optimizer or history."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from docs.plany.gibrid.prospective_839.fit_synthetic import fixture
from models_v2.gl3v.gibrid import core839
from model import design,unpack,predict
rng=np.random.default_rng(108397)
for m in (9,17):
    a,_,_=fixture(m)
    for head in ('I','S'):
        own=design(a,head);take=np.flatnonzero(a['selected'])
        main=core839.design(a['train_i'][take],a['train_s'][take],a['train_z'][take],a['train_c'][take],a['train_q'][take],a['active'],head)
        for key in ('x','weights','pen','ids','offsets','mu','nu','helmert'):np.testing.assert_array_equal(own[key],main[key])
        b=rng.normal(0,.15,own['x'].shape[1]);p=unpack(b,own,head);q=core839.unpack(b,main)
        for key in p:np.testing.assert_allclose(p[key],q[key],atol=1.e-14,rtol=0,equal_nan=True)
        f,meta=predict(a,p);g,other=core839.predict(q,a['active'],a['query_LJ'],a['query_z'],a['query_c'],a['query_q'],a['q0'],a['query_source_known'],a['query_pathreason']==0,a['query_valid'])
        np.testing.assert_allclose(f,g,atol=1.e-13,rtol=0)
        for key in meta:np.testing.assert_allclose(meta[key],other[key],atol=1.e-13,rtol=0,equal_nan=True)
print('PASS independent839 real-verifier helper design/centers/weights/unpack/query/mixed masks/privateK; no fit/history')

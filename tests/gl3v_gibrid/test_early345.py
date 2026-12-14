import json
import numpy as np
from models_v2.gl3v.gibrid.krug345_347 import digest,PATH,transform


def test_precommitted_decision():
    data = json.loads(PATH.read_text())
    assert data['card']==digest()
    for period,year in [('full','2016'),('T2019','2018')]:
        for row in data[period].values():
            for record in row.values():
                assert record['last_train']<year<record['first_val']
                assert record['first_val'].startswith(year)
                assert record['active']==(record['augmented']<record['base'])


def test_opt_out_and_zero():
    x = np.array([[0.,0.,0.],[8.,-6.,1.]])
    assert not transform(x,dict(active=False)).any()
    y = transform(x,dict(active=True,mean=[1.,1.,1.],scale=[1.,1.,1.]))
    np.testing.assert_array_equal(y,[[0.,0.,0.],[5.,-5.,0.]])

from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from rank01.demo import witness,edge
from key01.link import link,validate,WEIGHT,RANK,SELECT,EPS


def test_replay_both_original_vectors():
    ref,a,b = witness()
    old = deepcopy((a,b))
    raw,info = link(a,b)
    assert info['moved']==2 and info['rows']==3 and info['bytes']==36
    for x,y in zip((a,b),old):
        for k in (RANK,SELECT,'trades'):
            pd.testing.assert_frame_equal(x[k],y[k],check_exact=True)
    for damaged in [raw[:-1],bytes(len(raw)),raw[::-1],raw[12:]+raw[:12]]:
        with pytest.raises(ValueError):
            validate(damaged,a[RANK],b[RANK])
    with pytest.raises(ValueError):
        link(a,b,prior={})
    with pytest.raises(ValueError,match='STOP_REMOVAL'):
        link(*witness(90,104)[1:])


@pytest.mark.parametrize('k',['barov','trade_id','rank','removed'])
def test_exact_types(k):
    ref,a,b = witness()
    b[RANK][k] = b[RANK][k].astype(float)
    with pytest.raises(ValueError):
        link(a,b)


@pytest.mark.parametrize('k,v',[('cena_vhoda',0.),('cena_vyhoda',np.inf),
                                 ('vyhod',pd.Timestamp('2021-12-31'))])
def test_bad_value(k,v):
    ref,a,b = witness()
    for side in (a,b):
        for table in (RANK,SELECT,'trades'):
            side[table].loc[0,k] = v
    with pytest.raises(ValueError):
        link(a,b)


def test_second_scale():
    a,b = edge(.5),edge(.5)
    for t in (a,b):
        for key in ('trades',RANK,SELECT):
            z=t[key]
            z['rezultat']=z.trade_id.map({0:0.,1:-4.001e-12,2:-WEIGHT})
            if t is b:
                z['ves'] *= WEIGHT
            else:
                z.loc[z.trade_id==2,'rezultat']=-1.
    with pytest.raises(ValueError,match='scaled boundary'):
        link(a,b,True)

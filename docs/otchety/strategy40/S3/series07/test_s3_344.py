import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["price_h"]=np.arange(len(d["row"]))-90
    check(344,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(344,d,data(d),(r,m),k,lag)


def test_baseline():
    from stage344 import path
    d=uniform()
    rights=np.zeros_like(d['k'])
    rights[12:14,0]=True
    d['hour_o'][14,:2,0]=d['hour_c'][14,:2,0]=np.nan
    d['hour_o'][14,2,0]=110.
    x,daily=path(d,rights)
    assert x['fills'][12*9+2,0]==1
    assert x['held'][14*9+1,0] and x['fills'][14*9+2,0]==-1
    assert np.isclose(daily[12],-.0005/3)
    assert np.isclose(daily[14],(np.log(1.1)-.0005)/3)
    # Right stays active for the first name, a new meeting cancels the last ticket.
    d['hour_k'][12,:8,0]=False
    rights[13,1]=True
    x,_=path(d,rights)
    assert x['orders'][12*9+8,0]==1 and x['fills'][13*9,0]==0
    assert x['fills'][13*9+2,0]==1


def test_cut():
    from stage344 import path
    d=sample()
    rights=np.zeros_like(d['k'])
    rights[12:,0:3]=True
    first,daily=path(d,rights)
    d['price_h']=np.rint(daily*1.e12).astype(np.int64)
    t=94
    cut={k:v[:t+1].copy() for k,v in d.items()}
    for k in ('c','hour_o','hour_c'):
        cut[k][-1]=1000.
    cut['hour_k'][-1]=False
    cut['hour_div'][:]=1000.
    cut['month'][-1]=1
    rights[t]=False
    result,after=path(cut,rights[:t+1])
    cut['price_h']=np.rint(after*1.e12).astype(np.int64)
    np.testing.assert_array_equal(daily[:t],after[:t])
    for name in result:
        np.testing.assert_array_equal(first[name][:t*9],result[name][:t*9])
    for k in 'ABCDEFGIJ':
        e=((12,[0]),(t,[0,1]))
        np.testing.assert_array_equal(ex(d,k,e)['team'][t],ex(cut,k,e)['team'][t])


def test_days():
    d=uniform()
    d['price_h']=np.full(len(d['row']),-1)
    events=((12,[0]),(90,[0,1]))
    for k in 'AGCFJ':
        assert ex(d,k,events)['reasons'][90,1]
    d['price_h'][89]=100
    assert not ex(d,'A',events)['reasons'][90,1]
    d['c'][69:90,:2]=np.arange(100,79,-1)[:,None]
    assert ex(d,'B',events)['reasons'][90,1]
    d['fresh'][87,0]=False
    assert not ex(d,'B',events)['reasons'][90,1]


def test_gate():
    import stage344,pytest
    with pytest.raises(AssertionError):
        stage344.before(344,None,None,None,None,None)
    with stage344.core.context():
        assert stage344.a.count(344)==1281

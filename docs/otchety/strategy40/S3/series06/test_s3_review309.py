"""Synthetic coverage, normalization, timing of omitted months, unchanged transactions."""
from diagnostics309 import contrast,np


def book():
    m = np.r_[np.full(144,539),np.repeat(np.arange(540,624),21),623]
    f = np.zeros((len(m),17))
    return dict(months=m,main_P=np.ones_like(f),main_C=f.copy(),main_G=f.copy(),
                rights=f.copy(),main_fills=f.copy(),main_orders=f.copy())


def test_scaling():
    b,c = book(),book()
    b['main_P'] *= .5
    b['main_G'] += .001
    c['main_G'] += .0015
    v = contrast(b,c)
    assert v['ok'] and not v['win']
    assert v['net1']<0<v['eq1'] and v['net2']<0<v['eq2']
    assert v['tc2']==17 and v['mc1']==48 and v['minus1']==48


def test_same_money():
    b,c = book(),book()
    b['rights'][145,3] = 1
    v = contrast(b,c)
    assert not v['ok'] and not v['win'] and v['rights']==1 and v['main_fills']==0
    assert v['mc1']==v['mc2']==0


def test_calendar():
    b,c = book(),book()
    b['main_G'][np.isin(b['months'],[561,620]),0] = 1
    v = contrast(b,c)
    assert v['win'] and not v['ok']
    assert v['without1']==v['without2']==0 and v['plus1']==v['plus2']==1


def test_cluster():
    from cluster309 import cluster
    for m in (48,36):
        def one(a):
            return cluster(dict(series=a,affected=[True]*m))
        assert not one([1]*m)['fixed_blocked']
        assert one([100]+[-1]*(m-1))['fixed_blocked']
        assert one([100]+[-1]*(m-1))['start3']==-3*(m-3)
        assert not one([0]*m)['fixed_blocked']
        assert not one([-101]*m)['bound_ok']
        assert one([42]+[-20,-20,41]*(m//3-1)+[-20,-20])['start3']>0


def test_overlap():
    from over309 import describe,packed
    empty=packed(np.zeros(193,bool))
    a=packed(np.arange(193)<2)
    b=packed(np.arange(193)==1)
    r=describe(dict(x=(a,empty,b,np.array([1.,-2.])),y=(b,empty,b,np.array([3.,-1.]))))
    assert r.buy[0]==.5 and r.hour[0]==1 and np.isnan(r.sell[0])
    assert r.profit[0]==1/3 and r.loss[0]==.5


def test_front():
    from pareto309 import envelope,pd
    data=pd.DataFrame([[2,1],[1,1],[2,1],[1,2]],columns=['x','y'])
    assert list(envelope(data,['x','y']).index)==[0,2,3]

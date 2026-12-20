import numpy as np
import pytest

from audit_late348 import bridge, check_rows, delay_effect


def fixture(delay=0):
    fields='trigger_day day j release nday q buy sell lot debit posted'.split()
    dtype=[(k,'int64') for k in fields]+[(k,'float64') for k in ('o','x','guard')]
    dtype += [('reason','U8'),('over_in','?'),('over_out','?')]
    t=np.zeros(4,dtype=dtype)
    t['q']=100
    t['lot']=1
    t['o']=90
    t['x']=100
    t['j']=np.arange(len(t))
    t['nday']=-1
    t['release']=8
    t['buy']=10+delay
    t['sell']=224
    u=t.copy()
    u['sell']=440
    u['x']=103
    a=t.copy()
    a['day']=4
    a['o']=100+delay
    a['guard']=101
    a['buy']=8+delay
    a['x']=103
    a['posted']=100
    return t,u,a


def test_identical_price_and_lag():
    for delay in (0,1):
        t,u,a=fixture(delay)
        _,same=check_rows(t,u,a,delay,np.arange(10).astype('datetime64[D]'))
        out=bridge(t,u,a,a['q'],2)
        assert np.all(same==(delay==0))
        assert np.all(out['move']==10000*delay)
        assert np.all(out['impact']==400+2*delay)
        assert np.all(out['fees']==1000+5*delay)
        assert np.all(out['loss']==1400+10007*delay)


def test_second_calendar():
    base=fixture()
    late=fixture(1)
    late[2]['q'][0]=0
    base[2]['over_out'][1]=True
    late[2]['lot'][2]=3
    late[2]['q'][2]=99
    base[2]['lot'][2]=5
    split=delay_effect(base,late,np.array([False,False,True,True]))
    assert split['all']['first']['count']==[1,2]
    assert split['clean']['first']['count']==[0,2]
    assert split['all']['base']['excluded']==[1,0]
    assert split['clean']['late']['excluded']==[1,0]
    assert split['all']['lots']==[0,1]
    assert split['all']['delayed']['move']==[10000,19000]


@pytest.mark.parametrize('bad,reason',[('day','days'),('trigger_day','trigger'),('nday','trigger'),
                                       ('sell','final sale'),('o','same opening')])
def test_mismatch(bad,reason):
    t,u,a=fixture()
    a[bad][0]+=1
    with pytest.raises(ValueError,match=reason):
        check_rows(t,u,a,0,np.arange(10).astype('datetime64[D]'))


def test_no_trade():
    t,u,a=fixture()
    a['q']=0
    with pytest.raises(ValueError,match='common size'):
        bridge(t,u,a,u['q'],2)
    assert all(not x.any() for x in bridge(t,u,a,a['q'],2).values())

import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    check(345,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(345,d,data(d),(r,m),k,lag)


def scenario():
    d=uniform()
    d['hour_c'][12,8,0]=99.
    d['hour_c'][13,3,0]=101.
    d['hour_c'][13,8,0]=99.
    d['hour_o'][14,0,0]=101.
    d['hour_c'][14,:,0]=102.
    return d


def test_confirmations():
    d=scenario()
    for k in 'ADEFGIJBC':
        z=ex(d,k)
        assert z['fills'][9*13,0]==-1
        assert (z['reasons'][14,0]==3)==(k in 'ADEF')
        assert (z['reasons'][15,0]==3)==(k in 'BC')
    d['hour_c'][14,4,0]=np.nan
    d['hour_o'][14,4,0]=np.nan
    assert not ex(d,'B')['team'][15,0]
    d['hour_c'][14,0,0]=100.
    assert not ex(d,'C')['team'][15,0]


def rows(d):
    from stage345 import records
    base=np.zeros_like(d['k'])
    base[12:,:3]=True
    return records(d,base,ex(d,'A'),range(len(base)))


def test_timing():
    from stage345 import totals
    d=scenario()
    d['hour_o'][14,2,0]=110.
    first=rows(d)[0]
    assert first['signal']==120 and first['issue']==14 and first['at']==128
    assert first['close']=='lost' and first['outcome']=='filled'
    assert np.isclose(first['move'],100*np.log(110/101)/3)
    assert np.isclose(first['fee'],.05/3)
    assert totals([first])['steps']==8
    d['hour_c'][13,8,0]=d['hour_o'][13,8,0]=np.nan
    assert rows(d)[0]['close']=='missing'
    d['hour_k'][14,:,0]=False
    assert rows(d)[0]['outcome']=='break'


def test_control():
    from stage345 import a,method,core,patch,LABEL
    d=scenario()
    for seq in ('DEF','GIJ'):
        for k in seq[1:]:
            for field in ('team','held','fills'):
                np.testing.assert_array_equal(ex(d,seq[0])[field],ex(d,k)[field])
    with core.context(),patch.object(a,'method',method):
        assert a.count(345)==1309
        assert a.manifest(345,'01')['previews'][-1]==LABEL


def test_capture():
    from types import SimpleNamespace
    import stage345 as st
    d=scenario()
    base=np.zeros_like(d['k'])
    base[12:,:3]=True
    meeting=np.zeros(len(base),bool)
    meeting[12]=True
    def simulate(n,folder,emit,view):
        def invocation(key):
            return st.old.driver7.live3.compare(n,d,data(d),(base,meeting),key,(1,1))
        st.screen7.before(n,folder,view,range(len(base)),d,base)
        invocation('A')
        invocation('B')
        return dict(evidence={})
    with st.patch.object(st.core,'before',return_value={}), \
         st.patch.object(st.old.driver7.live3,'compare',compare), \
         st.patch.object(st.a,'CURRENT',SimpleNamespace(started=True)), \
         st.patch.object(st,'reconcile') as verify:
        info=st.calculate(345,None,None,None,simulate)
        verify.assert_called_once()
        assert info['evidence']['coverage'][st.LABEL]==rows(d)

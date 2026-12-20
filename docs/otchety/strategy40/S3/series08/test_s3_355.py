import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["ru"]=np.tile([1,-1,-1,1],(len(d["row"]),1))
    d["ru"][::2]=[1,1,-1,-1]
    check(355,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(355,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),4),int)
    d['ru'][26]=[1,-1,-1,1]
    d['c'][25,0:2]=95
    return d


def test_swap():
    d=tape()
    e=((26,[0,1,2]),)
    d['hh'][25,3:5]=1
    d['c'][25,3:5]=105
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'A',e,lag)
        assert v['reasons'][26,:5].tolist()==[1,0,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    d['ru'][26,2]=0
    assert not ex(d,'A',e)['reasons'].any()
    assert ex(d,'D',e)['reasons'][26,3]==2
    d['ru'][26,2]=-1
    assert ex(d,'G',e)['reasons'][26,0]==1
    d['fresh'][22,8:]=False
    assert not ex(d,'G',e)['reasons'].any()


def test_second():
    d=tape()
    d['hour_k'][25,:8]=False
    e=((25,[1]),)
    d['c'][23,4:7]=110
    d['c'][25,6]=105
    assert ex(d,'B',e)['reasons'][26,1]==1
    d['c'][25,5]=105
    assert not ex(d,'B',e)['reasons'].any()
    d['ru'][26,2]=0
    assert ex(d,'B',e)['reasons'][26,1]==1
    assert not ex(d,'E',e)['reasons'].any()
    d['ru'][26,3]=0
    assert not ex(d,'I',e)['reasons'].any()


def test_group():
    d=tape()
    e=((26,[0,1,2]),)
    d['ru'][26]=[1,1,-1,-1]
    d['c'][25,2:4]=110
    d['k'][24,2:4]=False
    d['hour_k'][24,:,2:4]=False
    assert ex(d,'C',e)['reasons'][26,2]==1
    d['ru'][26,2]=1
    assert ex(d,'F',e)['reasons'][26,2]==1
    assert not ex(d,'C',e)['reasons'].any()
    d['c'][25,3]=100
    assert not ex(d,'J',e)['reasons'].any()


def test_triple():
    from test_s3_350 import date,timedelta,Decimal,a
    import stage355
    assert a.count(355)==1623
    days=[date(2018,4,1)+timedelta(days=i) for i in range(24)]
    def test(seq,skip):
        rows=[(days[i],days[i-1],Decimal(6),None if j in skip else Decimal(v))
              for j,(i,v) in enumerate(zip(seq,[9,8,10]))]
        view=a.clock.history('ruonia',rows)
        obs=stage355.prepared(355,None,view,days,None,None)['features']['ru']
        assert not obs[:seq[-1]+1].any()
        return obs[seq[-1]+1].tolist()
    assert test([1,11,21],[])==[1,0,-1,1]
    for j in range(3):
        assert test([1,2,3],[j])==[0]*4
    for seq in ([1,12,13],[1,2,13]):
        assert test(seq,[])==[0]*4

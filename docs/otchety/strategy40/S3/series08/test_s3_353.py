import numpy as np
import flow8
from driver8 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    d=sample()
    d["fresh"][20:115]=True
    d["ru"]=np.tile([1,1,1],(len(d["row"]),1))
    check(353,d,keys="ABCDEFGIJ",cuts=(12,63,137,139))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(353,d,data(d),(r,m),k,lag)


def tape():
    d=uniform()
    d['ru']=np.zeros((len(d['row']),3),int)
    d['ru'][26]=[1,1,-1]
    d['c'][25,0:2]=95
    return d


def test_fall():
    d=tape()
    assert ex(d,'A')['reasons'][26,0]==1
    d['ru'][26,1]=0
    assert not ex(d,'A')['reasons'].any()
    assert ex(d,'G')['reasons'][26,0]==1
    d['ru'][26]=1
    assert not ex(d,'G')['reasons'].any()
    assert ex(d,'D')['reasons'][26,0]==1
    d['c'][25,1]=100
    assert not ex(d,'D')['reasons'].any()


def test_hold():
    d=tape()
    e=((26,[0,1,2]),)
    assert ex(d,'B',e)['reasons'][26,0]==1
    assert not ex(d,'E',e)['reasons'].any()
    d['ru'][26]=1
    assert not ex(d,'B',e)['reasons'].any()
    d['c'][25,:10]=95
    assert ex(d,'B',e)['reasons'][26,0]==1
    assert not ex(d,'I',e)['reasons'].any()


def test_swap():
    d=tape()
    d['hh'][24:,3:5]=1
    d['c'][25,3:5]=105
    e=((26,[0,1,2]),)
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        v=ex(d,'C',e,lag)
        assert v['reasons'][26,:5].tolist()==[1,0,0,2,0]
        assert v['fills'][26*9+1+lag[0],3]==1
    assert ex(d,'J',e)['reasons'][26,0]==1
    d['ru'][26,2]=0
    assert not ex(d,'C',e)['reasons'].any()
    assert ex(d,'F',e)['reasons'][26,3]==2
    d['fresh'][23,8:]=False
    assert not ex(d,'F',e)['reasons'].any()


def test_gap_and_zero():
    import stage353
    from test_s3_350 import date,timedelta,Decimal,a,mockrows
    d,b,days,_=mockrows(date(2021,4,10))
    dates=[date(2021,5,j) for j in (11,12,13,14,17,18,19,20)]
    vols=(10,11,11,None,None,None,9,10)
    rows=[(d0+timedelta(days=1),d0,Decimal(6+i),Decimal(v) if v else None)
          for i,(d0,v) in enumerate(zip(dates,vols))]
    view=a.clock.history('ruonia',rows)
    f,pubs,coverage=stage353.amount(view,days)
    assert coverage['amount']['second_gap']==4 and coverage['amount']['second_zero']==1
    missing=[days.index(t+timedelta(days=2)) for t in dates[3:7]]
    assert f[missing,0].all() and not f[missing,5:].any()
    assert all(pubs[k] is None for k in missing)
    requests,_=stage353.queries(d,b,days,f)
    for i,j,_,r in requests:
        if i in missing:
            assert r.x[-4:]==(1.,1.,0.,0.) and r.z==(0.,)
    alt=rows[:-1]+[(*rows[-1][:-1],Decimal(100))]
    clipped=stage353.amount(a.clock.history('ruonia',alt),days)[0]
    assert np.array_equal(f[:missing[-1]+1],clipped[:missing[-1]+1])
    assert not np.array_equal(f,clipped)
    assert a.count(353)==1569


def test_lag_and_fold(tmp_path):
    import stage353,review8
    from test_s3_350 import timedelta,Decimal,a,mockrows
    d,b,days,_=mockrows()
    days=tuple(days)
    rows=[(t,t-timedelta(days=1),Decimal(6+i%3),Decimal(5+i%4) if i%7 else None)
          for i,t in enumerate(days[::2])]
    forecast=stage353.prepared(353,tmp_path,a.clock.history('ruonia',rows),days,d,b)
    outputs=forecast['evidence']['screens']
    for label in ('normal','late'):
        with np.load(tmp_path/(label+'.npz')) as z:
            assert len(z['excluded'])==15
            assert len(review8.diagnostic(z,outputs[label]['results'])[0])==6
            assert not (z['forecast'][~z['available'],2]!=z['forecast'][~z['available'],0]).any()

"""No archive access. Synthetic fixtures only."""
from core import *
from metrics import (audit,cmp_status,decide_branch,combined,abs_diff)
from exact import unity
from datetime import timedelta
import numpy as np
import random,pytest

def data(n=180,seed=5):
    rng=random.Random(seed)
    return [(date(2014,5,12)+timedelta(days=k+(k//5)*2),k,rng.random()/1000) for k in range(n)]

def query(rv):
    d=date(2016,3,1)
    return profile('A',d,[(d-timedelta(days=k+1),k,float(x)) for k,x in reversed(list(enumerate(rv)))])

def test_windows_break_no_axis_compression():
    raw=data(90)
    rec=profiles('A',raw)
    assert rec[62]['fb'][-1]=='short'
    assert rec[63]['ok'] and rec[63]['u']==raw[62][0]
    assert rec[0]['E']==[.0001]*3
    a=query([0]*63)
    assert a['E']==[.0001]*3 and not a['ok']
    x=profile('IRAO',BRK+timedelta(days=1),[(BRK,0,9.)])
    assert x['E']==[.0001]*3 and 'break' in x['fb'][0]
    assert not query([1]*63)['ok']
    with pytest.raises(ValueError):profiles('A',raw+[raw[-1]])
    with pytest.raises(ValueError):profiles('A',[(BRK,0,float('nan'))])

def test_edge_positions():
    x=[1.]*63;x[0]=4.
    for j in (0,4,5,12,13,14,21,22,62):
        v=x.copy();v[j]+=5
        row=query(v)
        W=row['W']
        assert W[1:4]==tuple(Q(sum(z))/len(z) for z in [v[:5],v[5:22],v[22:]])
        assert W[17:19]==(Q(sum(v[5:13]))/8,Q(sum(v[14:22]))/8)
        assert W[-2:]==(Q(sorted(v[:5])[2]),Q(sorted(v[5:22])[8]))
        odd=[v[j-1] for j in range(6,23) if j!=14 and j%2]
        even=[v[j-1] for j in range(6,23) if j!=14 and not j%2]
        assert row['z'][5]==sign(row['g']*(ev(v[:5],odd)-ev(v[:5],even)))

def test_b_extremes():
    rng=random.Random(67)
    for _ in range(80):
        a=[rng.randrange(10) for j in range(5)]
        b=[rng.randrange(10) for j in range(17)]
        w,_,z,m=states(a+b+[1]*41)
        g,ma,mb,_=w
        dd=[g*(Q(sum(a)-v,4)-mb) for v in [min(a),max(a)]]
        dd+=[g*(ma-Q(sum(b)-v,16)) for v in [min(b),max(b)]]
        assert m==sign(min(dd)) and z[1]==int(min(dd)<=0)
        assert z[4]==int(max(dd)>=2*abs(ma-mb))
    assert query([1,1,1,1,6]+[1]*58)['m']==0
    assert query([0,5,5,5,5]+[3]*17+[1]*41)['z'][4]==1

def test_same_E_W():
    rows=[query(x+[7]*15+[3,10]+[1]*41) for x in ([1,3,7,9,13],[1,4,7,8,13])]
    assert rows[0]['E']==rows[1]['E'] and rows[0]['W']==rows[1]['W']
    assert rows[0]['z'][0]!=rows[1]['z'][0]
    rows=[query(x+[1]*58) for x in ([1,1,1,1,6],[2]*5)]
    assert rows[0]['E']==rows[1]['E'] and rows[0]['z'][1]!=rows[1]['z'][1]
    aa=[5]*5
    rng=random.Random(9)
    for _ in range(100):
        near=[4]*8;far=[1,7]*4
        rng.shuffle(far)
        a=query(aa+near+[10]+far+[1]*41)
        b=query(aa+far+[10]+near+[1]*41)
        assert a['E']==b['E'] and a['z'][2]==-b['z'][2]!=0
        if a['W']==b['W']:break
    assert a['W']==b['W']

def test_rare_and_exact_round():
    h=Q(1,2**53);mid=Q(1)+h;u=math.nextafter(1.,2.)
    assert finite(mid)==1 and finite(mid-h*h)==1 and finite(mid+h*h)==u
    assert finite(mid+2*h)==math.nextafter(u,2.)
    assert certified_round(mid,mid+h*h) is None
    assert certified_round(Q(0),Q(1,2**1075))==0.
    assert certified_round(Q(0),Q(1,2**1074)) is None
    assert price_fn(Q(1))[0]==0 and price_fn(Q(1),Q(1))[0]==1
    assert price_fn(Q(u),Q(1))[0]==1
    assert price_fn(Q(u))[0]==Q(math.log(u))
    assert choose([1.,1.,1.],1.)==5
    assert choose([1.,u,2.],1.)==5 and choose([1.,u,2.],u)==22
    assert resolve(0,[(Q(6),1),(Q(2),-1),(Q(3),-1)])==0
    assert unity([(Q(3,2),1),(Q(2,3),1)])
    with pytest.raises(ArithmeticError):finite(float('inf'))

def test_exact_solver():
    solver=Solver([[1]],[1],1)
    for k in (-1,0,1):
        m=2**108+2**55+k
        assert solver.value([m],0,2**108)[0]==float(Q(m,2**108))
    # Rational half not necessarily representable on the solution grid
    a=1<<298
    s=Solver([[a+1,a],[a,a+1]],[1,-1],1)
    assert s.fallback()==[1,-1]
    assert s.value([1,0],0,1)[0]==1

def test_ridge():
    raw=data(145);r=profiles('A',raw)
    S,tr=mature('A',raw,r,date(2016,1,1))
    fit=Fit(S)
    q=r[-1]
    f,cd,mu,_=fit.predict(q)
    X=np.array([fit.aug(a) for a,b in S],float)
    Y=np.array([b for a,b in S])
    for rule in BASE:
        ix=columns(rule)
        z=X[:,ix]
        scale=z.std(axis=0)
        keep=np.array([fit.valid[i] for i in ix])
        z=z[:,keep];scale=scale[keep]
        std=(z-z.mean(axis=0))/scale
        beta=np.linalg.solve(np.einsum("ni,nj->ij",std,std)+22*np.eye(std.shape[1]),np.einsum("ni,n->i",std,Y-Y.mean()))
        x=np.array(fit.aug(q),float)[ix][keep]
        val=Y.mean()+np.einsum("i,i->",(x-z.mean(axis=0))/scale,beta)
        assert abs(mu[rule]-max(0,val))<1e-14
    assert len(f)==25
    assert [len(columns(k)) for k in ['W','P1','H1','H']]==[22,24,26,28]
    assert len(fit.params()[0])==11

def test_cold_and_constant():
    row=query([2]*5+[1]*58)
    f,c,m,_=Fit([(row,1.)]*21).predict(row)
    assert not c['active'] and f['LP2']==row['E'][1]
    fit=Fit([(row,0.)]*22)
    f,c,m,_=fit.predict(row)
    assert c['active'] and set(m.values())=={0.}
    assert not any(fit.valid) and not c['vz1']
    assert f['P1']==f['W']==f['T1']==f['H1']==f['H']
    assert not fit.predict(query([1]*5+[2]*58))[1]['active']
    assert not fit.predict(query([2]*63))[1]['active']

def test_one_sign():
    a=query([2]*5+[1]*58)
    b=query([0,0,0,0,10]+[1]*58)
    c=query([1]*5+[2]*58)
    fit=Fit([(a,1.),(b,2.),(c,3.)]*10)
    assert not fit.predict(c)[1]['vz2'] and fit.predict(b)[1]['vz2']
    assert fit.aug(c)[24:26]==(0,0)

def test_prefix_and_label():
    h=data(200); cut=h[149][0]; q=h[175][0]
    h[105]=(h[105][0],105,0.)
    h2=[(t,i,v if t<cut else 10.) for t,i,v in h]
    def run(training,query_history):
        rec=profiles('A',training)
        S,tr=mature('A',training,rec,cut)
        assert all(r['tp']<cut for r in tr) and tr[-1]['tp']==h[148][0]
        assert tr[-1]['date']==h[126][0] and any(not y for _,y in S)
        fit=Fit(S)
        a=profile('A',q,[v for v in query_history if v[0]<q])
        return fit.params(),fit.predict(a),a
    future=[(t,i,v if t<q else 4.) for t,i,v in h]
    assert run(h,h)==run(h[:149],h[:175])==run(h2,future)
    assert run(h,h)==run(h,h)
    broken=[(t+(BRK-h[120][0]),j,v) for t,j,v in h]
    _,tr=mature('IRAO',broken,profiles('IRAO',broken),date(2017,1,1))
    assert tr[98]['state']=='break'

def test_no_change_and_decision():
    assert combined(['pass','fail','unavailable'])=='unavailable'
    assert decide_branch(['unavailable']*2+['fail']*2,'pass',3)=='insufficient_support'
    assert decide_branch(['pass']*3+['fail'],'pass',3)=='pass'
    a=[['fail' if j==k else 'pass' for j in range(4)] for k in range(3)]
    assert decide_branch([combined(x) for x in zip(*a)],'pass',3)=='fail'
    r=dict(eligible_rows=1,eligible_names=8,m17=.01,J=.005,mse_mu=.001,within=.001,eligible_gain=.02,wins=8)
    assert cmp_status(r,True)=='insufficient_support' and cmp_status(r,False)=='pass'
    assert cmp_status(r,False,False)=='unavailable'
    r['eligible_rows']=0
    assert cmp_status(r,False)=='unavailable'

def test_metric():
    rr=[]
    for i in ('a','b'):
        for j in range(3):
            values={k:1. for k in RULES}
            values['P1']=1.5
            values['codes']={k:22 for k in BASE}
            values['codes'].update(active=True,vz1=False,vz2=True,vz3=True,vt1=True,vt2=True,vt3=True)
            values['mu']={k:values[k] for k in BASE}
            rr.append((i,date(2018,1,j+1),date(2018,2,j+1),2.,values))
    a,b,c=audit(rr,['a','b'],[])
    assert a['P1/W']['within']==a['P1/W']['J']==0.
    assert a['P1/W']['eligible_rows']==0 and a['P1/W']['changed_rows']==6
    assert a['P1/W']['D']>0 and a['P1/W']['largest_tp']==date(2018,2,1)
    assert a['H/H3']['D']==0
    assert audit(rr[:3],['a','b'],[]) is None

def test_end_to_end():
    import experiment as e
    import metrics,csv,io,gzip
    raw={name:data(151,j) for j,name in enumerate(NAMES)}
    q=[];cut=raw[NAMES[0]][122][0]
    tags=dict(branch='synthetic',block='2014',h=22)
    for name in NAMES:
        h=raw[name]
        r=profiles(name,h)
        p=e.panel(name,h,r,cut,date(2015,1,1))
        assert len(p['params'])==11 and len(p['slopes'])==6
        for f,c,m in zip(p['forecasts'],p['codes'],p['mu']):
            assert not ({'tp','y'}&set(c))
            assert all(f['L'+b]==max(m[b],min(f[k] for k in MEMLAB)) for b in BASE)
            q.append((name,f['date'],dict(**f,codes=c,mu=m)))
    labels,sc=e.labels(raw,tags,date(2015,1,1),q)
    assert len(sc)==17*7 and len(labels)==17*29
    # Another asset's future records cannot affect pre-fixed queries.
    i=NAMES[0]
    altered=dict(raw)
    altered[NAMES[-1]]=altered[NAMES[-1]][:4]
    assert e.panel(i,altered[i],profiles(i,altered[i]),cut,date(2015,1,1))==e.panel(i,raw[i],profiles(i,raw[i]),cut,date(2015,1,1))
    proof=[]
    scores=metrics.audit(sc,NAMES,proof)
    dec=metrics.decide(tags,scores,sc)
    assert len(dec)==3 and len(scores[1])==306
    led=e.ledger(tags,scores)
    assert len(led)==349 and sum(r['attempts'] for r in led)==25
    assert len(e.ledger(dict(tags,block='2015Q1'),None))==43
    assert len(e.ledger(tags,None))==349
    for v in scores[0].values():
        assert abs(v['m17']-v['day']-v['within'])<1e-12
    rawbuf=io.BytesIO()
    class InMemory:
        def __truediv__(self,s):return self
        def open(self,mode):
            class Memory(io.BytesIO):
                def close(self):
                    rawbuf.write(self.getvalue());super().close()
            return Memory()
    e.dump(InMemory(),'sample',led)
    assert len(list(csv.DictReader(io.StringIO(gzip.decompress(rawbuf.getvalue()).decode()))))==349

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
        return [model.export() for model in fit.models.values()],fit.predict(a),a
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
        assert len(p['params'])==5 and len(p['support'])==5
        for f,c,m in zip(p['forecasts'],p['codes'],p['mu']):
            assert not ({'tp','y'}&set(c))
            assert all(f['C'+b]==max(m[b],min(f[k] for k in MEMLAB)) for b in BASE)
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
    assert len(dec)==3 and len(scores[1])==204
    led=e.ledger(tags,scores)
    assert len(led)==229 and sum(r['attempts'] for r in led)==13
    assert len(e.ledger(dict(tags,block='2015Q1'),None))==25
    assert len(e.ledger(tags,None))==229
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
    assert len(list(csv.DictReader(io.StringIO(gzip.decompress(rawbuf.getvalue()).decode()))))==229

def test_metric():
    rr=[]
    for i in ('a','b'):
        for j in range(3):
            values={k:1. for k in RULES}
            values.update(E5=1.,E22=1.5,E63=2.,L=2.,CL=2.)
            values['codes']={k:5 for k in BASE}
            values['codes']['L']=63
            values['codes'].update({'active'+r:1 for r in BASE})
            values['codes'].update({'diff'+r.replace('/',''):1 for r in PAIRS})
            values['mu']={k:values[k] for k in BASE}
            rr.append((i,date(2018,1,j+1),date(2018,2,j+1),2.,values))
    a,b,c=audit(rr,['a','b'],[])
    assert a['L/W']['within']==a['L/W']['J']==0.
    assert a['L/W']['eligible_rows']==6 and a['L/W']['rank2']==6
    assert a['L/W']['D']>0 and a['L/W']['largest_tp']==date(2018,2,1)
    assert a['A/H']['D']==0 and a['A/H']['eligible_names']==0
    assert a['A/H']['eligible_rows']==6 and cmp_status(a['A/H'],True)=='insufficient_support'
    assert audit(rr[:3],['a','b'],[]) is None

def test_prices():
    x=[1.]*63;x[0]=math.nextafter(1.,2.)
    a=query(x)
    assert a['ok'] and a['g']==1 and len(set(a['E']))==1
    assert factors(a['E'])[2]==0
    assert factors([1.,1.,2.])[2]==Q(1,2)
    assert factors([1.,1.,x[0]])[2]>0
    xx=[(a,0.)]*22;f=Fit(xx)
    d,c,m,p=f.predict(a)
    assert all(c[k]==5 for k in BASE)
    assert c['activeL'] and all(not c['active'+k] for k in 'RAH')
    assert all(v==0 for v in m.values()) and not f.keep
    f=Fit(xx[1:]);d,c,m,p=f.predict(a)
    assert not c['active'] and c['reason']=='short' and all(c[k]==22 for k in BASE)
    assert not Fit(xx).predict(query([1]*5+[2]*58))[1]['active']
    assert not Fit(xx).predict(query([1]*63))[1]['active']

def test_orthogonality_and_intervals():
    r=[query([k]*5+[1.]*58) for k in (0.25,2.,4.)]
    s=[(r[j%3],(j%7)*.5) for j in range(22)]
    f=Fit(s)
    assert len(f.keep)>2 and len(set(v['g'] for v,y in s))==2
    assert f.diff['diffAH']
    for k in BASE:
        solver=f.models[k]
        true=f.exact(k);assert sum(true)==22
        for ell,u,y in zip(solver.lo,solver.hi,true):
            assert ell<=y*DWEIGHT<=u
        b,avg=solver.fallback()
        for v,beta in zip(solver.vec,b):assert abs(beta*DEN-v)<=solver.radius
        assert sum(t*(Q(y)-avg[-1]-sum((x['W'][j]-avg[j])*v for j,v in zip(f.keep,b))) for t,(x,y) in zip(true,s))==0
        for rec in r:
            val=avg[-1]+sum((rec['W'][j]-avg[j])*v for j,v in zip(f.keep,b))
            assert solver.value(rec['W'])[0]==float(max(0,val))
    # q and p: direct sum over three pairs, with shared scalar mean.
    for rec in r:
        e=list(map(Q,rec['E']))
        for yy in (Q(0),Q(1,7)):
            m=Q(5,9)
            assert sum(((yy-m)*(1/b-1/a))**2 for a,b in combinations(e,2))==factors(e)[2]*(yy-m)**2

def test_weighted_ridge():
    raw=data(175);s,_=mature('A',raw,profiles('A',raw),date(2016,1,1))
    fit=Fit(s);x=profiles('A',raw)[-1]
    y=np.array([v for rec,v in s])
    X=np.array([rec['W'] for rec,v in s],float)
    ix=fit.keep;X=X[:,ix]
    z=(X-X.mean(0))/X.std(0)
    z=np.column_stack([np.ones(len(s)),z])
    xx=np.r_[1.,(np.array(x['W'],float)[ix]-X.mean(0))/X.std(0)]
    U=np.diag([0]+[22]*len(ix))
    for k in BASE:
        wt=np.array(fit.models[k].lo,float)/DWEIGHT
        if k=='A':
            part=np.array(fit.parts,float)
            d=np.sqrt(part*len(s)/part.sum())
            lhs=np.einsum('ij,ik,il->kl',d*d,z,z)
            rhs=np.einsum('ij,ik,i->k',d*d,z,y)
        else:
            lhs=np.einsum('i,ij,ik->jk',wt,z,z)
            rhs=np.einsum('i,ij,i->j',wt,z,y)
        beta=np.linalg.solve(lhs+U,rhs)
        a=np.einsum('i,i->',xx,beta)
        assert abs(fit.predict(x)[2][k]-max(0.,a))<1e-14

def test_factors():
    a,b,c=[factors(r) for r in ((1,2,3),(2,4,6),(2,2,3))]
    assert a[0]==4*b[0] and a[1]==b[1] and a[0]==c[0] and a[1]!=c[1]
    u=query([2]*5+[1]*58);v=query([4]*5+[2]*58)
    f=Fit([(u,1.),(v,2.)]*11)
    assert not f.diff['diffAL'] and not f.diff['diffRW'] and f.diff['diffLW']
    assert f.predict(u)[2]['L']==f.predict(u)[2]['A']

def test_single_effective():
    a=query([math.nextafter(1.,2.)]+[1.]*62)
    b=query([3.]*5+[1.]*58)
    fit=Fit([(a,1.)]*21+[(b,2.)])
    assert fit.keep
    for k in ('R','A'):
        assert fit.exact(k)==[0]*21+[22]
        assert fit.models[k].fallback()[0]==[0]*len(fit.keep)
        assert fit.predict(a)[2][k]==2.

def test_exact_midpoint():
    a=query([1.5]*5+[1.]*58)
    b=math.nextafter(1.,2.)
    for v in (1.,b):
        u=math.nextafter(v,2.)
        f=Fit([(a,u),(a,v)]*11)
        assert set(f.predict(a)[2].values())=={float((Q(u)+Q(v))/2)}

def test_chronology():
    h=data(220);s=h[141][0]
    h[85]=(h[85][0],85,0.)
    h2=[(t,i,v if t<s else 99.) for t,i,v in h]
    p=profiles('A',h);p2=profiles('A',h2)
    subset=profiles('A',h[:141]);assert p[:141]==p2[:141]==subset
    f=Fit(mature('A',h,p,s)[0])
    before=[m.export() for m in f.models.values()]
    for row in p2[141:]:
        assert f.predict(row)==f.predict(row)
    assert before==[m.export() for m in f.models.values()]
    assert profile('A',s,h[:141])==p[141]==p2[141]

def test_overlap_two_synthetic_paths(monkeypatch):
    import pandas as pd,experiment as e,gzip,csv,io
    # Synthetic calendar with gaps and a distinct, extended suffix.
    dates=[date(2014,6,9)+timedelta(days=k) for k in range(90)]
    dates+=[date(2015,month,1)+timedelta(days=k) for month in (1,4,7,10) for k in range(4)]
    dates+=[date(2016,3,7),date(2017,4,6),date(2018,1,1)]
    raw=pd.DataFrame([(i,t,1.+int(j%3==1)) for i in NAMES for j,t in enumerate(dates)],
                    columns=['ticker','date','rv'])
    raw.date=pd.to_datetime(raw.date)
    sources={2016:raw.loc[raw.date.dt.year<=2016],2018:raw}
    store={}
    class InMemory:
        def __init__(self,k=''):self.k=k
        def __truediv__(self,k):return InMemory(k)
        def read_bytes(self):return store[self.k]
        def open(self,mode):
            key=self.k
            class Buffer(io.BytesIO):
                def close(self):
                    if not self.closed:store[key]=self.getvalue()
                    super().close()
            return Buffer()
    # Do not open historical R14 outputs, even for the common equations.
    def check(tables):
        assert len(tables['by_block'])==72 and len(tables['support'])==18*17*5
        assert all(r['date']<=date(2016,12,31) for r in tables['forecasts'] if r['branch']=='E2016')
    monkeypatch.setattr(e,'compare_r14',check)
    def prohibit(*args,**kwargs):raise AssertionError('history access')
    monkeypatch.setattr(e,'read',prohibit)
    out=InMemory()
    qs=e.freeze(sources,out)
    assert len(qs)==18 and 'labels.csv.gz' not in store and 'frozen.csv.gz' in store
    e.assess(qs,sources,out)
    ledger=list(csv.DictReader(io.StringIO(gzip.decompress(store['R15A_EARLY_LEDGER.csv.gz']).decode())))
    assert len(ledger)==858 and sum(int(r['attempts']) for r in ledger)==234
    assert {r['status'] for r in ledger}=={'unavailable'}

def test_explicit_controlled_effects():
    v=query([1.5]*5+[1]*58)
    f=Fit([(v,1.)]*22)
    assert not any(f.diff.values())
    assert all(f.models[k].intercept_error==0 for k in BASE)
    # Distinct bounded actions, two equal E; rankings after unique sorting.
    p=[1.,1.,2.]
    assert choose(p,1.)==5 and choose(p,2.)==63
    assert len(set(p))==2 and factors(p)[2]==Q(1,2)
    # Prime factors with rational cyclic differences: additivity alone
    # cannot identify common reconstructed m.
    p=[Q(1),Q(2),Q(3)]
    edges=[Q(1),Q(2),Q(-3)]
    assert sum(edges)==0 and len({edges[j]/(1/p[(j+1)%3]-1/p[j]) for j in range(3)})>1

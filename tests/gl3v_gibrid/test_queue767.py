from decimal import Decimal as D,localcontext
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue767 as r,screen767 as s,queue746 as prev


def test_restrictions():
    c,p,a=D(1),D('.5'),D('2')
    def avg(c1,n,t):
        batch=[r.decompose((c1,int(i<n),t*int(i<n)),c,p,a) for i in range(4)]
        return tuple(sum(u)/4 for u in zip(*batch))
    assert avg(c,3,a)==(0,D('.5'),0)
    assert avg(c,2,4)==(0,0,1)
    assert avg(2,2,a)==(1,0,0)
    assert sum(avg(D('.5'),3,a))==0
    assert avg(c,3,4)==(0,D('.5'),D('1.5'))
    assert sum(avg(c,3,4))==3-p*a


def test_projection():
    with localcontext() as ctx,r.mp.workdps(88):
        ctx.prec=80
        u=r.U
        w=[[u]*4,[u]*4,[u,-u,u,-u]]
        rank,beta,sigma=r.project(w,[1,1,1,1])
        assert rank==1 and max(map(abs,beta))<D('1e-50')
        assert r.residual(w,beta,sigma)==w[-1]
        w[-1]=[v+u for v in w[-1]]
        rank,beta,sigma=r.project(w,[1,1,1,1])
        assert abs(sum(beta)-1)<D('1e-50') and abs(sigma-1)<D('1e-50')


def sample():
    f=np.random.default_rng(77)
    s=np.datetime64('2015-03-01')+np.arange(45)
    v=s[:,None]+np.ones((45,17),dtype='i8')*5
    x=f.integers(-r.U,r.U,(45,17,32))
    x[...,0]=24
    x[...,1]=1
    x[...,2]=14
    x[...,3:5]=f.integers(0,4,(45,17,2))
    y=f.uniform(.5,2.,v.shape)
    j=f.integers(0,2,v.shape)*y/2
    xp=f.uniform(1,2,v.shape)
    return s,v,x,y,j,xp


def test_time():
    with localcontext() as ctx,r.mp.workdps(88):
        ctx.prec=80
        t,v,x,y,j,F=sample()
        cut=t[32]
        def issue(a):
            k,b,d,q,o,f=a
            mask=b<cut
            archive=s.data.sample(k,q,b,o,d,mask)+(f[mask],)
            prev.support([archive],cut)
            info,model=r.fit(archive,'l',True)
            assert info['ready']
            return r.apply(x[[32]],'l',F[[32]],model)
        normal=issue((t,v,x,y,j,F))
        later=issue((t[:27],v[:27],x[:27],y[:27],j[:27],F[:27]))
        x[33:]=0
        y[27:]=200
        j[27:]=100
        alt=issue((t,v,x,y,j,F))
        for i in (0,1):
            for name,p in normal[i].items():
                assert np.array_equal(p,alt[i][name]) and np.array_equal(p,later[i][name])
        with pytest.raises(ValueError):
            prev.support([(t,t+5,t)],cut)


def test_missing():
    t,v,x,y,j,F=sample()
    forecasts,p,_,_=r.apply(x,'l',F,r.fit(None,'l',True)[1])
    assert all(np.array_equal(a,F) for a in forecasts.values()) and (p['B0']==.5).all()
    x[...,0]=0
    model=(True,(),D(1),(1,D('.52'),D(1),D(2)),(D(1),)*6)
    forecasts,p,_,_=r.apply(x,'l',F,model)
    assert all(np.array_equal(a,F) for a in forecasts.values()) and (p['B1']==.5).all()
    assert r.clip(D('.6'))==.5 and r.clip(-D('.6'))==-.5


def test_names():
    base=dict.fromkeys(s.cache621.PARENTS)
    keys=[dict.fromkeys(k+'_'+t for t in ('F0','T','V','O')) for k in 'LSW']
    assert len(s.merge(base,keys))==17
    keys[0]['XP']=None
    with pytest.raises(ValueError):
        s.merge(base,keys)


def test_held_block():
    with localcontext() as ctx,r.mp.workdps(88):
        ctx.prec=80
        t,v,x,y,j,F=sample()
        old=[]
        early=t<t[30]
        mask=v<t[30]
        arch=s.data.sample(t,y,v,j,x,mask)+(F[mask],)
        bases=dict.fromkeys(s.cache621.PARENTS,F[~early])
        issued={}
        for k in r.KEYS:
            _,model=r.fit(arch,k,True)
            issued[k]=(r.apply(x[~early],k,F[~early],model),model[3])
        table=s.merge(bases,[a[0][0] for a in issued.values()])
        for k,((_,p,_,side),center) in issued.items():
            a=r.effects(y[~early],j[~early],v[~early],F[~early],side,center)
            assert abs(a['gain']-a['linear']+a['cost'])<1.e-12
            for prob in p.values():
                assert 0<=r.brier(y[~early],j[~early],prob)['brier']<=1
        assert all(np.isfinite(a).all() for a in table.values())


def test_full_driver_without_files(monkeypatch):
    from pathlib import Path
    with localcontext() as ctx,r.mp.workdps(88):
        ctx.prec=80
        t,v,x,y,j,F=sample()
        mask=v<t[30]
        arch=s.data.sample(t,y,v,j,x,mask)+(F[mask],)
        issued={}
        for k in r.KEYS:
            _,model=r.fit(arch,k,True)
            issued[k]=(r.apply(x,k,F,model),model[3])
        monkeypatch.setattr(s.p,'query',lambda *args:{'t':np.zeros_like(y)})
        out={a:[] for a in ['ledger','groups','effects','params','prob']}
        key=dict(branch='T',block='2016',h=5)
        s.score(key,out,issued,(s.io.BytesIO(),s.io.BytesIO()),list('ABCDEFGHIJKLMNOPQ'),
                t,y,v,j,None,dict.fromkeys(s.cache621.PARENTS,F),True)
        assert len(out['ledger'])==17 and len(out['prob'])==2
        support=s.pd.DataFrame([{**key,'active':1,'signal':k} for k in r.KEYS])
        decisions=list(s.decide(support,{a:s.pd.DataFrame(v) for a,v in out.items()}))
        assert len(decisions)==3

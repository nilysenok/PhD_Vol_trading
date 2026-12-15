import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue659 as g,screen659 as s


def toy(n=39):
    rng=np.random.default_rng(42)
    base={h:{m:np.exp(rng.normal(size=(n,17))) for m in g.PARENTS} for h in g.H}
    dates=np.arange(np.datetime64('2015-02-01'),np.datetime64('2015-02-01')+n)
    names=[f'T{j:02}' for j in range(17)]
    panel=pd.DataFrame(dict(ticker=np.tile(names,n),date=np.repeat(dates,17),
                            rv=np.exp(rng.normal(size=n*17))))
    return dates,names,panel,base


def sample():
    d,n,p,b=toy(53)
    x=g.features(b)
    lab=s.targets(p,n,d[-1],d)
    lab[0][0][0,0]=0.
    lab[1][0][2,4]=1.e6
    return d,n,b,x,g.sample(n,d,x,b,lab)


def test_geometry():
    for a,b,out in [([1.,0.],[0.,1.],[.5,.5]),([2.,0.],[1.,0.],[1.,0.]),
                    ([1.,0.],[-1.,0.],[0.,0.]),([1.,1.],[1.,1.],[1.,1.])]:
        z,r=g.segment(np.array(a),np.array(b))
        np.testing.assert_array_equal(z,out)
        assert r['gap']>=-1.e-13


def test_groups():
    d,n,b,x,sm=sample()
    c=g.cube(g.merge([sm],d[-1]+1))
    v,ids,state,_,_=c
    for key in g.CHANNELS:
        old,new=g.pairs(c,0,key)
        assert old[1].max()<new[1].min()
        for _,days,i,j,p in [old,new]:
            assert np.isclose(p.sum(),1.)
            for day,own in zip(days,i):
                avail=ids[:,v==day].ravel()
                assert own==avail[0]
                z=j[np.isin(j,avail)]
                if key=='S':
                    np.testing.assert_array_equal(z,[own])
                elif key=='V':
                    ref=avail[[17,34]]
                    np.testing.assert_array_equal(z,ref[ref>=0])
                else:
                    ref=avail[1:17]
                    np.testing.assert_array_equal(z,ref[(ref>=0)&(state[ref]==state[own])])
    c[1][17::17,:]=-1
    assert not g.pairs(c,0,'V')[0][1].size


def test_bounds():
    d,n,b,x,sm=sample()
    co,a,mu=g.fit([sm],d[-1]+1)
    assert len(mu)==153 and any(row['t']>0. for row in mu)
    assert all(min(row['gaina'],row['gainb'])+1.e-11>=row['lower'] for row in mu)
    pred,parts=g.apply(x,b,co)
    assert all(abs(z).max()<=.2+1.e-15 for z in parts.values())
    np.testing.assert_array_equal(co['SU'][0],co['SR'][1])
    assert not np.array_equal(parts['SU'],np.roll(parts['SR'],-1,axis=-1))


@pytest.mark.parametrize('channel','SVA')
def test_decision(channel):
    rows=[]
    groups=[]
    for rule in g.PARENTS+g.MODES:
        for period in s.blocks(2016):
            other='S' if channel!='S' else 'A'
            value={channel+'R':.8,other+'R':.2}.get(rule,1.)
            rows.append(dict(rule=rule,h=5,branch='full',block=str(period),loss=value))
        for i in range(17):
            groups.append(dict(rule=rule,h=5,key=i,axis='ticker',branch='full',dq=value/17))
    inputs=dict(ledger=pd.DataFrame(rows),groups=pd.DataFrame(groups))
    def positive():
        return s.decision(inputs).set_index('signal').loc[channel,'passed']
    assert positive()
    for c in list(g.PARENTS)+['F0']+[channel+m for m in 'EDKLU']:
        ix=inputs['ledger'].rule==c
        inputs['ledger'].loc[ix,'loss']=.7
        assert not positive()
        inputs['ledger'].loc[ix,'loss']=1.


def test_support_and_clock():
    d,n,b,x,sm=sample()
    with pytest.raises(ValueError):
        g.fit([sm],d[-1])
    keep=sm[1]!=0
    _,cold,rows=g.fit([tuple(v[keep] for v in sm)],d[-1]+1)
    assert cold['base_t']==0. and all(r['t']==0. for r in rows)
    info=g.fit([],d[0])[1]
    assert info['N']==0 and not info['active']
    with pytest.raises(ValueError):
        s.viable([dict(block=str(y),branch=t,passed=0) for t,y in s.ENDS])


def test_future():
    d,n,p,b=toy(70)
    for cut in (1,43,59):
        before=s.targets(p,n,d[cut-1],d[:cut])
        short=s.truncate(b,cut)
        for obj in b.values():
            for z in obj.values():
                z[cut:]=99.
        p.loc[p.date>d[cut-1],'rv']=999.
        new=s.targets(p.loc[p.date<=d[cut-1]],n,d[cut-1],d[:cut])
        for a,v in zip(before,new):
            for i,j in zip(a,v):
                np.testing.assert_array_equal(i,j)
        np.testing.assert_array_equal(g.features(b)[:,:cut],g.features(short))


def test_chain():
    d,n,p,b=toy(64)
    tag='full'
    data={}
    frames=[p.assign(date=pd.date_range('2014-10-01',periods=64).repeat(17))]
    for block in s.blocks(2016):
        dates=pd.date_range(block.start_time,periods=64)
        frames.append(p.assign(date=dates.repeat(17)))
        for h in g.H:
            data[tag,h,str(block)]=b[h]
    out={k:[] for k in ('ledger','moments','fit','features','counts','gains','groups','decomposition','transfer')}
    s.branch(tag,2016,pd.concat(frames,ignore_index=True).assign(jump=0.),data,out,s.io.BytesIO(),s.io.BytesIO())
    assert len(out['ledger'])==360
    assert len(out['moments'])==765
    assert len(s.decision({k:pd.DataFrame(v) for k,v in out.items()}))==9

import numpy as np
import livecheck3 as l
import weight180
import money


def execute(d,core,key,lag):
    g = l.data(d)
    m = weight180.compare(180,d,g,core,key,lag)
    rights = m['team'].repeat(9,axis=0)
    x = l.author70.execute(g['o'],g['k'],rights,l.dated148.clock(rights),*lag)
    for k in x:
        if k in m:
            np.testing.assert_array_equal(m[k],x[k])
    if key in 'ABE':
        x.update(reasons=m['reasons'],events=m['event'])
        x.update(weight180.scale(dict(g,right=rights),x,key,lag))
        u,v = (fn(g,x['weight']) for fn in (money.account,money.alternative))
        for k in u:
            np.testing.assert_allclose(u[k],v[k],atol=1e-12,rtol=0)
        _,ledger = money.ledger(g,x['weight'],x)
        assert abs(ledger['total_pp']-(u['G']-u['C']).sum()*100/17)<1e-8
        m.update(x)
    return m


def test_synthetic():
    d = l.market()
    r,m = l.dated148.schedule(148,d)
    core = r['C'],m['C']
    for key in 'ABCDEF':
        for lag in ((1,1),(2,1),(1,2),(2,2)) if key in 'ABC' else ((1,1),):
            sim = execute(d,core,key,lag)
            t = 61
            clip = {k:v[:t+1].copy() for k,v in d.items()}
            for k in ('hour_c','hour_o','c','hh'):
                clip[k][t] = np.nan
            clip['hour_k'][t] = clip['hour_k'][t-1,8]
            clip['fresh'][t] = clip['passed'][t] = False
            short = execute(clip,tuple(v[:t+1] for v in core),key,lag)
            for k in ('team','event','reasons'):
                np.testing.assert_array_equal(sim[k][:t+1],short[k])
            if 'weight' in sim:
                np.testing.assert_equal(sim['weight'][:9*t],short['weight'][:9*t])


def transfer():
    d = l.market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hour_c'][15,3,1] = 110
    r = np.zeros_like(d['k'])
    r[12:15,0] = r[15:,1] = True
    m = np.arange(len(r))
    return d,(r,(m==12)|(m==15))


def test_size():
    d,h = transfer()
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        a = execute(d,h,'A',lag)
        assert a['weight'][15*9+lag[1]-1,0]==.5
        assert a['weight'][16*9+lag[0]+1,1]==.5
        b = execute(d,h,'B',lag)['weight']
        assert b[15*9+lag[0]+1,1]==2/3
        if lag[0]==1:
            assert b[15*9+5,1]==1
        else:
            assert b[15*9+6,1]==2/3


def test_missing():
    d,h = transfer()
    d['hour_o'][15,0,0]=d['hour_c'][15,0,0]=np.nan
    a = execute(d,h,'A',(1,1))
    assert a['reasons'][15,0]==1 and a['reasons'][16,1]==0
    assert a['weight'][16*9+2,1]==1


def test_turnover_and_lag():
    from audit180 import amounts
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        d,h = transfer()
        d['hour_c'][15,4,1] = 120
        d['hour_k'][19:,:,1] = False
        d['k'][19:,1] = False
        for key in 'ABE':
            m = execute(d,h,key,lag)
            t = 15*9
            change = m['rebalance']
            actual = abs(change).sum()
            if key=='A':
                assert actual==3 and change[t+lag[1]-1,0]==-.5
                assert change[t+18+lag[1]-1,0]==-.5
                assert change[t+9+lag[0]+1,1]==.5
            elif key=='B':
                assert actual==4 and change[t+2*lag[0]+3,1]>0
                assert change[t+lag[0]+1,1]==2/3
            else:
                assert np.isclose(actual,2+4/3)
            x = money.account(l.data(d),m['weight'])
            assert np.isclose(x['C'].sum()/17,actual*.0005/3)
            def pad(v,count):
                return np.pad(v,((count,0),(0,0)))
            valid = np.isfinite(l.data(d)['o'])
            fields = {k:pad(v,144) for k,v in x.items()}
            for k in ('orders','rebalance','weight','held','fills','topups'):
                fields[k] = pad(m[k],144*9)
            fields['rights'] = pad(m['team'],144).repeat(9,axis=0)
            fields['reasons'] = pad(m['reasons'],144)
            fields['episodes'],info = money.ledger(l.data(d),m['weight'],m)
            info['max_slots'] = int(m['held'].sum(1).max())
            scenario = {(1,1):'main',(2,1):'entry',(1,2):'exit',(2,2):'both'}[lag]
            amounts({scenario+'_'+k:v for k,v in fields.items()},scenario,key,info,pad(valid,144*9))

"""Independent diagnostic loss/group algebra; arrays supplied after root gate."""
import math
import numpy as np

TOL=1e-11


def close(actual,expected,tol=TOL):
    np.testing.assert_allclose(np.asarray(actual,float),np.asarray(expected,float),atol=tol,rtol=0)


def weights(y):
    ok=np.isfinite(y)&(y>0);n=ok.sum(0)
    assert y.ndim==2 and y.shape[1]==17 and n.min()>0 and not np.isinf(y).any()
    return ok,np.broadcast_to(1/(17*n),y.shape)


def groups(clock,ok,w,rho,b,ordinary,linear,cost):
    rows=[]
    for key in sorted(set(clock[ok].tolist())):
        take=ok&(clock==key);ww=w[take];r=rho[take];bb=b[take]
        W=math.fsum(ww);A=math.fsum(ww*r*np.exp(-bb));B=math.fsum(ww*r)
        z=math.log(A/B)
        rows.append(dict(group=str(key),n=int(take.sum()),W=W,
            ordinary=math.fsum(ordinary[take]),profile=W*z+math.fsum(ww*bb),scale=A-B-W*z,
            linear_gain=math.fsum(linear[take]),convex_cost=math.fsum(cost[take])))
    return rows


def check_rows(actual,expected):
    assert len(actual)==len(expected)
    for a,e in zip(actual,expected):
        assert a['group']==e['group'] and a['n']==e['n']
        for k in ('W','ordinary','profile','scale','linear_gain','convex_cost'):close(a[k],e[k])
        close(a['ordinary'],a['profile']+a['scale'])


def check_concentration(actual,validated):
    ordered=sorted(validated,key=lambda r:(r['ordinary'],r['group']))
    total=-math.fsum(r['ordinary'] for r in validated)
    assert actual['n']==len(validated);close(actual['total_gain'],total)
    for k,row in zip((1,5),actual['removed']):
        assert row['k']==k and row['n_removed']==min(k,len(validated))
        assert row['groups']==[r['group'] for r in ordered[:k]]
        close(row['remaining_gain'],total+math.fsum(r['ordinary'] for r in ordered[:k]))


def contrast(out,y,f,base,ok,w,s,v):
    b=np.zeros(y.shape);rho=np.zeros(y.shape)
    b[ok]=np.log(f[ok]/base[ok]);rho[ok]=y[ok]/base[ok]
    linear=w*(rho-1)*b;cost=w*rho*(np.expm1(-b)+b);ordinary=cost-linear
    direct=np.zeros(y.shape)
    r1=y[ok]/f[ok];r0=y[ok]/base[ok]
    direct[ok]=w[ok]*(r1-np.log(r1)-r0+np.log(r0))
    close(ordinary,direct);assert cost.min()>=-1e-14
    expected=dict(logratio=b,rho=rho,linear_gain=linear,convex_cost=cost,ordinary_delta=ordinary,gain=-ordinary)
    for field,value in expected.items():close(out['cells'][field],value)
    for label,clock in (('origin',s),('target_date',v)):
        rows=groups(clock,ok,w,rho,b,ordinary,linear,cost)
        check_rows(out['groups'][label],rows)
        check_concentration(out['concentration'][label],out['groups'][label])
        close(math.fsum(r['ordinary'] for r in rows),math.fsum(ordinary.flat))
        transfer=next(r for r in out['transfer_rows'] if r['grouping']==label)
        for field in ('ordinary','profile','scale','linear_gain','convex_cost'):
            close(transfer[field],math.fsum(r[field] for r in rows))
    return rho,b,linear,-ordinary

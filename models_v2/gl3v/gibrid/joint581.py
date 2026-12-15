"""K584. Joint penalized QLIKE in the space of 51 forecast slopes."""
from functools import partial,lru_cache
from math import fsum
import subprocess
import sys
import numpy as np
import pandas as pd

from . import krug579_581 as base, krug564_566 as runner
from .krug579_581 import FEATURES, OK, KEY, K, ROOT, EXTRA, prepare, day
from .round_batch import guard

SPEC = sys.modules[__name__]
all_forecasts = True
adjust = partial(runner.adjust,spec=SPEC)
TASK = ['h','ticker']


def preflight():
    base.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_joint581.py'],check=True)


def profile(*_):
    # runner.sample prepares F, then we fit the multivariate response once.
    return {}


def exposure(x):
    past = x[x.date.lt(runner.START)&x.ranks_ready.eq(1)]
    a = past.groupby('ticker').joint_signed.agg(['size','sum'])
    a = a.reindex(sorted(x.ticker.unique()),fill_value=0)
    if len(a)!=17:
        raise ValueError('universe')
    e = (11.+a['sum'])/(22.+a['size'])
    a['z'] = e-fsum(e)/17.
    return a


def geometry(tasks,z,method):
    h,t = zip(*tasks)
    m = np.eye(len(tasks))
    market = np.equal.outer(h,(1,5,22)).astype(float)
    if method=='T':
        return m,m
    if method==63:
        ix = {key:i for i,key in enumerate(tasks)}
        penalty = m.copy()
        for ticker in sorted(set(t)):
            if all((a,ticker) in ix for a in (1,5,22)):
                one,five,last = [m[ix[a,ticker]] for a in (1,5,22)]
                row = (last-five)/np.log(22./5.)-(five-one)/np.log(5.)
                penalty += np.outer(row,row)
        return m,penalty
    if method==5:
        design = np.column_stack((market,np.equal.outer(t,sorted(set(t)))))
    elif method==22:
        design = np.column_stack((market,market*z[:,None]))
    elif method=='V':
        design = market
    else:
        raise ValueError(method)
    q,s,_ = np.linalg.svd(design,full_matrices=False)
    return q[:,s>1.e-12*s.max()],m


def mv(a,b):
    return np.einsum('ij,j->i',a,b)


def objective(theta,d,w,a,penalty):
    b = d*theta[:,None]
    with np.errstate(over='ignore'):
        v = a*np.exp(-b)
    reg = mv(penalty,theta)
    loss = (v+w*b).sum()+11.*np.dot(theta,reg)
    grad = ((w-v)*d).sum(1)+22.*reg
    hessian = np.diag((v*d*d).sum(1))+22.*penalty
    return loss,grad,hessian


def solve(tasks,z,w,a,method):
    q,penalty = geometry(tasks,z,method)
    p = w[:,1]/w.sum(1)
    d = np.arange(2)-p[:,None]
    theta = np.zeros(len(tasks))
    for _ in range(80):
        loss,g,h = objective(theta,d,w,a,penalty)
        grad = mv(q.T,g)
        err = np.linalg.norm(grad)
        if err<=5.e-14:
            break
        small = np.einsum('ij,ik->jk',q,np.einsum('ij,jk->ik',h,q))
        direction = mv(q,np.linalg.solve(small,grad))
        step = 1.
        if err>=1.e-6:
            while objective(theta-step*direction,d,w,a,penalty)[0]>loss:
                step *= .5
                if step<2.**-50:
                    raise ArithmeticError('line search')
        theta -= step*direction
    residue = np.linalg.norm(mv(q.T,objective(theta,d,w,a,penalty)[1]))
    if not residue<=1.e-11:
        raise ArithmeticError(('gradient',method,residue))
    return theta


def matched(frame,result):
    level = {key:s[0]+s[1] for key,(_,_,(_,s)) in result.items()
             if s and s[0]>0. and s[2][5]>=22}
    g = frame.loc[frame.date.ge(runner.START)&frame.ranks_ready.eq(1),
                  TASK+['tp','B','y','down_joint']].copy()
    g['level'] = [level.get(key,np.nan) for key in zip(g.h,g.ticker)]
    g = g[g.level.notna()]
    g = g[g.groupby(TASK).down_joint.transform('nunique').eq(2)].copy()
    if not np.isin(g.down_joint,[0.,1.]).all() or g.duplicated([*TASK,'tp']).any():
        raise ValueError('input')
    g['w'] = 1./(g.groupby('tp').ticker.transform('nunique')*
                 g.groupby(['tp','ticker']).h.transform('size'))
    g['r'] = g.y/(g.B*g.level)
    if not np.isfinite(g.r).all() or g.r.lt(0.).any():
        raise ValueError('ratio')
    return g


def assemble(g,load):
    tasks,rows = [],[]
    for key,u in g.groupby(TASK,sort=True):
        tasks.append(key)
        stats = []
        for j in (0,1):
            v = u.loc[u.down_joint.eq(j)]
            stats.append((fsum(v.w),fsum(v.w*v.r)))
        rows.append(stats)
    if not tasks:
        return {}
    w,a = np.asarray(rows).transpose(2,0,1)
    p = w[:,1]/w.sum(1)
    features = load.loc[[key[1] for key in tasks],['size','sum','z']].to_numpy(float)
    out = {key:{} for key in tasks}
    for method in ('T','V',*K):
        theta = solve(tasks,features[:,2],w,a,method)
        multipliers = np.exp(theta[:,None]*(np.arange(2)-p[:,None]))
        if not (np.isfinite(multipliers)&(multipliers>0.)).all():
            raise ArithmeticError('multiplier')
        table = np.column_stack((features,w,a,p,multipliers,theta))
        for i,key in enumerate(tasks):
            for k in (K if method in ('T','V') else [method]):
                label = method if method in ('T','V') else 'P'
                out[key][k,label] = None,table[i],0.,0.
    return out


def fit(data,cut):
    stat,result = runner.fit(data,cut,spec=SPEC)
    g = matched(runner.mem.mature(data,cut),result)
    for key,solutions in assemble(g,exposure(data[0])).items():
        result[key][2][1][3].update(solutions)
    return stat,result


def sign(s,k):
    b = s[3][k,'P'][1][-1]
    return b,0 if abs(b)<=1.e-12 else int(np.sign(b))


def forecast(g,s,k,label):
    mult = s[3][k,label][1][8+g.down_joint.to_numpy(dtype=int)]
    return g.B.to_numpy()*(s[0]+s[1])*mult,0,float(abs(np.log(mult)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(579,check or all_cuts,581)
    preflight()
    if all_cuts:
        decision = ROOT/'early_581/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_581').mkdir(exist_ok=True)
        day.save(ROOT/'deep_581/COEF.csv',runner.coefficients(True,581,trained).to_csv(index=False),check)
    else:
        runner.early(check,581,trained,prepare,SPEC)

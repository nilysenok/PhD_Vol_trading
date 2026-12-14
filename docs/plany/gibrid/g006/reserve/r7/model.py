"""Card R7, 4da49f22a. Forecast layer without access to files."""
from collections import defaultdict
from decimal import Decimal as D, localcontext
from itertools import combinations
import numpy as np
import pandas as pd

PREC = 96
Z,O = D(0),D(1)
N = range(17)
EDGES = list(combinations(N,2))
ANCHORS = {'K14':'F','K11':'G'}
RULES = list('VINABC')+[f'X{k:02}' for k in range(1,17)]
KEYS = ['ticker','date']
QUERY = KEYS+['F','G']
FIELDS = QUERY[2:]+['f1','g1','f5','g5','rv']


def same(x,y):
    if not (x.is_finite() and y.is_finite() and abs(x-y)<=D('1e-55')*max(O,abs(x),abs(y))):
        raise ArithmeticError((x,y))


def moments(dates):
    """Sufficient statistics for weighted cross-entropy, each edge once."""
    T = len(dates)
    tables = {r:{} for r in 'ABC'}
    for i,j in EDGES:
        p,w,e = [],[],[]
        for z in dates:
            w.append((z[i]+z[j])/2)
            p.append(z[i]/(z[i]+z[j]))
            e.append(sum(z[k] for k in N if k not in (i,j))/15)
        if not T:
            continue
        for rule,ws in [('A',[O]*T),('B',w),('C',e)]:
            s = sum(ws)
            weighted = sum(x*y for x,y in zip(ws,p))/s
            mean = sum(p)/T
            cov = sum((x-s/T)*(y-mean) for x,y in zip(ws,p))/T
            same(weighted,mean+cov/(s/T))
            if rule=='B':
                same(weighted,sum(z[i] for z in dates)/sum(z[i]+z[j] for z in dates))
            v = [x*T/(16*s) for x in ws]
            same(sum(v),D(T)/16)
            tables[rule][i,j] = (sum(v),sum(x*y for x,y in zip(v,p)),
                                sum(v)**2/sum(x*x for x in v),weighted,cov)
    return tables


def solve(h,g):
    """Strictly positive definite Hessian. Gaussian elimination without pivoting."""
    b = [row+[-x] for row,x in zip(h,g)]
    for k in N:
        if b[k][k]<=0:
            raise ArithmeticError('Hessian')
        for i in range(k+1,17):
            f = b[i][k]/b[k][k]
            for j in range(k+1,18):
                b[i][j] -= f*b[k][j]
    out = [Z]*17
    for i in reversed(N):
        out[i]=(b[i][-1]-sum(b[i][j]*out[j] for j in range(i+1,17)))/b[i][i]
    return out


def objective(t,edges):
    ex=[v.exp() for v in t]
    return 17*sum(v*v for v in t)/2+sum(
        s*((ex[i]+ex[j]).ln()-t[j])-a*(t[i]-t[j])
        for (i,j),(s,a,*_) in edges.items())


def fit_edges(edges):
    t = [Z]*17
    halves = 0
    for step in range(101):
        ex = [v.exp() for v in t]
        g = [17*v for v in t]
        h = [[D(17) if i==j else Z for j in N] for i in N]
        for (i,j),(s,a,*_) in edges.items():
            ratio = ex[i]/(ex[i]+ex[j])
            delta = s*ratio-a
            g[i] += delta
            g[j] -= delta
            curvature = s*ratio*(1-ratio)
            h[i][i] += curvature
            h[j][j] += curvature
            h[i][j] -= curvature
            h[j][i] -= curvature
        err = max(map(abs,g))
        if err<=D('1e-65'):
            if abs(sum(t))>D('1e-62'):
                raise ArithmeticError('centering')
            return t,dict(steps=step,halves=halves,err=err,center=sum(t))
        if step==100:
            break
        d = solve(h,g)
        slope = sum(x*y for x,y in zip(d,g))
        if slope>=0:
            raise ArithmeticError('slope')
        full = err<=D('1e-30')
        base = None if full else objective(t,edges)
        length = O
        for j in range(101):
            trial = [x+length*y for x,y in zip(t,d)]
            if full or objective(trial,edges)<=base+length*slope/4:
                t = trial
                halves += j
                break
            length /= 2
        else:
            raise ArithmeticError('line search')
    raise ArithmeticError('iterations')


def validate(p,cols):
    if (p.duplicated(KEYS).any() or p[KEYS].isna().any(axis=None)
            or not (np.isfinite(p[cols]) & p[cols].gt(0)).all(axis=None)):
        raise ValueError('input')


def fit(history,tau,roster):
    names=sorted(roster)
    if len(names)!=17 or len(set(names))!=17:
        raise ValueError('roster')
    p=history[(history.date<tau)&(history.tp<tau)].sort_values(KEYS)
    validate(p,FIELDS)
    if (not p.ticker.isin(names).all() or p.duplicated(['ticker','tp']).any()
            or not p.date.lt(p.tp).all()):
        raise ValueError('history')
    spreads = [(D(min(row.F,row.G))/D(min(row.F,row.G,row.f1,row.f5,row.g1,row.g5))).ln()
               for row in p.itertuples(index=False)]
    a = sum(spreads)/len(p) if len(p) else Z
    cells,stats,edges,groups = [],[],[],[]
    for anchor,key in ANCHORS.items():
        by_date = defaultdict(dict)
        personal = {i:[] for i in names}
        for row in p.itertuples(index=False):
            z = D(row.rv)/D(getattr(row,key))
            by_date[row.tp][row.ticker] = z
            personal[row.ticker].append(z)
        v = (sum(sum(x) for x in personal.values())+D(17))/(len(p)+17)
        I = [(sum(x)+17*v)/(len(x)+17) for x in personal.values()]
        bs = dict(V=[v]*17,I=I,N=[v*17*x/sum(I) for x in I])
        dates = []
        for u,obs in sorted(by_date.items()):
            if len(obs)==17:
                dates.append([obs[i] for i in names])
            groups.append(dict(anchor=anchor,tp=u,n=len(obs),
                               missing=','.join(i for i in names if i not in obs)))
        theta = {}
        for rule,table in moments(dates).items():
            t,info = fit_edges(table)
            theta[rule]=t
            stats.append(dict(anchor=anchor,rule=rule,T=len(dates),rows=len(p),a=a,**info))
            edges.extend(dict(anchor=anchor,rule=rule,i=names[i],j=names[j],weight=s,
                              vp=vp,ess=ess,share=share,cov=cov)
                         for (i,j),(s,vp,ess,share,cov) in table.items())
            ex = [x.exp() for x in t]
            bs[rule] = [v*17*x/sum(ex) for x in ex]
        for k in range(1,17):
            bs[f'X{k:02}'] = bs['A'][k:]+bs['A'][:k]
        for rule,b in bs.items():
            if rule!='I':
                same(sum(b)/17,v)
            for i,name in enumerate(names):
                if not b[i].is_finite() or b[i]<=0:
                    raise ArithmeticError('scale')
                cells.append(dict(ticker=name,anchor=anchor,rule=rule,b=b[i],
                                  theta=theta[rule][i] if rule in theta else None,
                                  n=len(personal[name])))
    return a,dict(cells=cells,convergence=stats,edges=edges,groups=groups)


def predict(history,query,tau,names):
    if list(query.columns)!=QUERY or query.empty or not query.ticker.isin(names).all():
        raise ValueError('query')
    validate(query,QUERY[2:])
    if query.date.lt(tau).any() or query.date.ge(tau+pd.DateOffset(months=3)).any():
        raise ValueError('time')
    with localcontext() as ctx:
        ctx.prec=PREC
        a,log=fit(history,tau,names)
        b={(x['ticker'],x['anchor'],x['rule']):x['b'] for x in log['cells']}
        scale=(-a).exp()
        output=[]
        for row in query.itertuples(index=False):
            lower=D(min(row.F,row.G))*scale
            upper=D(max(row.F,row.G))
            for anchor,key in ANCHORS.items():
                F=D(getattr(row,key))
                data=dict(ticker=row.ticker,date=row.date,anchor=anchor,F=row.F,G=row.G,
                          a=a,lower=lower,upper=upper)
                for rule in RULES:
                    raw=F*b[row.ticker,anchor,rule]
                    data['raw_'+rule]=raw
                    data['clip_'+rule]=max(lower,min(raw,upper))
                output.append(data)
        return pd.DataFrame(output),log

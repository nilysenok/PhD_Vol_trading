"""Fractional positions in units of one slot. No redistribution of released capital."""
import numpy as np
from panel70 import demand,o


def lag(x):
    return np.vstack([np.zeros((1,x.shape[1])),x[:-1]])


def model(target,amount):
    new = target & (lag(target)==0)
    last = np.maximum.accumulate(np.where(new,np.arange(len(target))[:,None],0),axis=0)
    return target*amount[last,np.arange(target.shape[1])]


def sizes(orders,fills,held,amount,delay):
    n,m = fills.shape
    when = np.full((n,m),-1,int)
    t,j = np.where(orders>0)
    u = t+delay+(t%9!=8)
    keep = u<n
    demand(len(np.unique(u[keep]*m+j[keep]))==keep.sum(),'two live submissions')
    when[u[keep],j[keep]] = t[keep]
    x,y = np.where(fills>0)
    q = when[x,y]
    demand((q>=0).all(),'orphan purchase')
    direct = np.zeros_like(amount,dtype=float)
    direct[x,y] = amount[q,y]
    weighted = model(held,direct)
    # Backward lookup on the order tape for every actual purchase.
    peer = np.zeros_like(weighted)
    for col in range(m):
        buys = np.where(fills[:,col]>0)[0]
        sales = np.where(fills[:,col]<0)[0]
        for k,start in enumerate(buys):
            stop = sales[k] if k<len(sales) else n
            decisions = [i for i in (start-delay,start-delay-1) if i>=0 and orders[i,col]>0
                         and i+delay+int(i%9!=8)==start]
            demand(len(decisions)==1,'ambiguous decision')
            peer[start:stop,col] = amount[decisions[0],col]
    np.testing.assert_array_equal(weighted,peer)
    demand(np.array_equal(weighted>0,held) and weighted.max()<=1,'exposure')
    return weighted


def account(g,weight):
    o_,c,d = g['o'],g['c'],g['div']
    valid = np.isfinite(o_)
    n,m = weight.shape
    carry = lag(weight)
    demand(not ((carry!=weight)&~valid).any() and np.all(weight>=0) and weight.sum(1).max()<=3,'size')
    idx = np.arange(n)[:,None]
    last = np.maximum.accumulate(np.where(valid,idx,-1),axis=0)
    old = np.vstack((np.full((1,m),-1),last[:-1]))
    mark = np.where(old>=0,c[old,np.arange(m)],o_)
    gross = carry*np.log(np.where(valid,(o_+d)/mark,1.))+weight*np.log(np.where(valid,c/o_,1.))
    def day(field):
        return field.reshape(-1,9,m).sum(1)*17/3
    count = valid.reshape(-1,9,m).sum(1)
    return dict(P=day(weight*valid)/np.maximum(1,count),G=day(gross),
                C=day(.0005*abs(weight-carry)),E=day(weight*(carry==0)),M=count>0)


def alternative(g,weight):
    n,m = weight.shape
    data = {k:np.zeros((n//9,m)) for k in ('P','G','C','E')}
    seen = np.zeros_like(data['P'],bool)
    for j in range(m):
        t = np.flatnonzero(np.isfinite(g['c'][:,j]))
        w = weight[t,j]
        prev = np.r_[0.,w[:-1]]
        open_,close,pay = [g[field][t,j] for field in ('o','c','div')]
        g1 = w*np.log(close/open_)
        g1[1:] += prev[1:]*(np.log(open_[1:]/close[:-1])+np.log1p(pay[1:]/open_[1:]))
        counts = np.bincount(t//9,minlength=n//9)
        seen[:,j] = counts>0
        for key,v in dict(P=w,G=g1,C=.0005*abs(w-prev),E=w*(prev==0)).items():
            data[key][:,j] = np.bincount(t//9,weights=v,minlength=n//9)*(17/3)
        data['P'][:,j] /= np.maximum(1,counts)
    return dict(data,M=seen)


def ledger(g,weight,execution):
    rows = []
    for j in range(weight.shape[1]):
        t = np.where(np.isfinite(g['o'][:,j]))[0]
        w = weight[t,j]
        orders = execution['fills'][t,j]
        entry,sale = np.where(orders>0)[0],np.where(orders<0)[0]
        op,cash,close = [g[key][t,j] for key in ('o','div','c')]
        for k,i in enumerate(entry):
            edge = k>=len(sale)
            b = len(w) if edge else sale[k]
            # Split the path at every executed rebalance.
            chunks = np.r_[i,i+1+np.flatnonzero(np.diff(w[i:b])),b]
            value,previous = 0.,0.
            for a,z in zip(chunks[:-1],chunks[1:]):
                last = z if z<len(w) else z-1
                end = op[z] if z<len(w) else close[-1]
                value += w[a]*(np.log(end/op[a])+np.log1p(cash[a+1:last+1]/op[a+1:last+1]).sum())
                value -= .0005*abs(w[a]-previous)
                previous = w[a]
            if not edge:
                value -= .0005*previous
            rows.append((j,t[i],len(weight) if edge else t[b],value*100/3,int(edge)))
    trades = np.array(rows).reshape(-1,5)
    closed = np.sort(trades[trades[:,4]==0,3])[::-1]
    left = trades[trades[:,4]>0,3]
    tail = int(np.ceil(len(closed)*.05))
    return trades,dict(closed=len(closed),edge=len(left),edge_pp=left.sum(),total_pp=trades[:,3].sum(),
             without_top_5_pp=closed[tail:].sum()+left.sum(),top_count=tail,
             orders=int(np.count_nonzero(execution['orders'])),filled=int(np.count_nonzero(execution['fills'])))


def book(f,g,w,execution):
    direct = account(g,w)
    peer = alternative(g,w)
    err = max(np.abs(direct[k].astype(float)-peer[k]).max() for k in direct)
    demand(err<=1e-12 and np.array_equal(direct['M'],f.w.M),'cash')
    wide = o.M.Wide(dates=f.w.dates,Ct=direct['C'],scale=o.S,**direct)
    trades,detail = ledger(g,w,execution)
    demand(abs(detail['total_pp']-100*(wide.G-wide.C).sum()/17)<1e-8,'trade sum')
    return wide,trades,dict(detail,max_error=err,max_slots=int(execution['held'].sum(1).max()))

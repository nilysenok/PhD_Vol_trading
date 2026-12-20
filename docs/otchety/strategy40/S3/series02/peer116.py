"""Walk previously resolved switches on a fresh replay for each historical cutoff."""
import numpy as np
import peer70
from peer115 import selection as pairwise


def measures(g,f):
    obs = peer70.execute(g['o'],g['k'],g['right'],g['month'],1,1,False)
    n = len(f.ds)
    accepted = np.zeros((n,17,17,4),bool)
    sizes = np.zeros(accepted.shape,int)
    values = np.zeros((n,17,17,3))
    ranking = f.hh.astype(float).copy()
    ranking[~(f.fresh&np.isfinite(ranking))] = np.nan
    last = g['k'].copy()
    last[1:] &= ~g['k'][:-1]
    starts = last.reshape(-1,9,17).any(axis=1)
    days = np.flatnonzero(f.reset&f.row)
    for k,d in enumerate(days):
        history = []
        for u,prior in enumerate(days[:k]):
            t = prior*9
            end = days[u+1]*9
            was = obs['held'][t-1].astype(bool)
            _,matched = pairwise('A',t,was,np.zeros(17,bool),None,g,None)
            for i,j in matched:
                if not (f.fresh[prior-1,i] and f.fresh[prior-1,j]):
                    continue
                fills = obs['fills']
                buys = np.where(fills[t:end,j]==1)[0]
                sales = np.where(fills[t:end,i]==-1)[0]
                if not len(buys) or not len(sales) or buys[0]<=sales[0]:
                    continue
                a = t+sales[0]
                b = t+buys[0]
                if not (fills[b:d*9,j]==-1).any():
                    continue
                mature = bool(u>=2 and g['right'][days[u-2]*9,i])
                paid = np.log(g['o'][b,j]/f.close[prior-1,j])
                price = g['o'][a,i]
                sale = np.log(price/f.close[prior-1,i])
                plus = sale+np.log1p(g['div'][a,i]/price)
                history.append((mature,.001+max(paid-sale,0.),max(0.,plus),max(paid,0.)))
        old = g['right'][9*d-1]
        seats = g['right'][9*d]
        for i in np.where(old&~seats)[0]:
            group = bool(k>=2 and g['right'][days[k-2]*9,i])
            costs = [cost for kind,cost,_,_ in history if group==kind]
            threshold = np.quantile(costs,.5) if costs else .001
            debit = .001+sum(h[2] for h in history)/max(1,len(history))
            delay = .0005+sum(h[3] for h in history)/len(history) if history else 0.
            for j in np.where(seats&~old)[0]:
                reversed_ = completed = live = 0
                for day in range(1,d):
                    if live and (ranking[day,j]<=ranking[day,i] or starts[day,j]):
                        reversed_ += live*int(ranking[day,j]<=ranking[day,i])
                        completed += live
                        live = 0
                    if ranking[day-1,j]<=ranking[day-1,i] and ranking[day,j]>ranking[day,i]:
                        live += 1
                sizes[d,i,j] = completed,reversed_,len(costs),len(history)
                accepted[d,i,j,0] = completed>0 and reversed_/completed<.5
                values[d,i,j] = np.round((threshold,debit,delay),12)
                if d<22 or any(not f.fresh[a,b] for a in (d-1,d-22) for b in (i,j)):
                    continue
                x = np.log(f.close[d-1,j]/f.close[d-22,j])
                y = np.log(f.close[d-1,i]/f.close[d-22,i])
                margin = np.round(x-y,12)
                b,p,q = values[d,i,j]
                accepted[d,i,j,1] = margin>b
                accepted[d,i,j,2] = margin>p and (not history or np.round(x,12)>q)
                accepted[d,i,j,3] = margin>.001
    return accepted,sizes,values


def selection(key,t,held,pending,old,g,stats):
    kept,partners = pairwise(key,t,held,pending,old,g,stats)
    for x,y in partners:
        kept[x] = not stats[0][t//9,x,y,dict(A=0,B=1,C=2,F=3)[key]]
    return kept,partners


def release(*args):
    return False

"""Descriptive positions and episode overlap in the already signed trials."""
import numpy as np


def describe(book,k0=False):
    k,m = book['state'],book['months']
    assert len(k)==9*len(m) and np.array_equal(np.unique(m[144:]),np.arange(540,624))
    orders = book['main_orders']
    fills = book['main_fills']
    trades = book['trades']
    np.testing.assert_array_equal(fills.cumsum(axis=0),book['main_held'])
    start = k&~np.vstack((np.zeros((1,17),bool),k[:-1]))
    serial = start.cumsum(0)
    lengths = [np.bincount(serial[k[:,j],j]) for j in range(17)]
    entries = {}
    monthly = 0
    seen = set()
    durations = []
    remaining = []
    for j,t,u,v,edge in sorted(trades.tolist()):
        t,j,u = int(t),int(j),int(u)
        assert fills[t,j]==1 and (t,j) not in seen and u>=t
        seen.add((t,j))
        assert (u==len(k) and edge) or (not edge and fills[u,j]==-1)
        options = [a for a in (t-2,t-1) if a>=0 and orders[a,j]==1 and a+1+int(a%9!=8)==t]
        if not options and k0:
            assert t>0 and t%9==0 and m[t//9]!=m[t//9-1] and k[t-1,j]
            assert book['rights'][t,j] and not book['rights'][t-1,j] and not book['main_held'][t-1,j]
            options = [t-1]
            monthly += 1
        assert len(options)==1 and k[options[0],j]
        key = (j,int(serial[options[0],j]))
        if key not in entries:
            entries[key] = [t,0.,0,int(lengths[j][key[1]])]
        entries[key][1] += v
        entries[key][2] += u-t
        (remaining if edge else durations).append(u-t)
    assert len(trades)==(fills==1).sum()
    assert abs(sum(v[1] for v in entries.values())-trades[:,3].sum())<1.e-8
    first = np.array([m[v[0]//9] for v in entries.values()])
    days = np.array([v[3] for v in entries.values()])
    net = np.array([v[1] for v in entries.values()])
    span = np.array([v[2] for v in entries.values()])
    out = dict(monthly=monthly,episodes=len(entries),tickets=len(seen),edge=len(remaining),closed=len(durations),
          episode_hours=np.quantile(days,[.25,.5,.75]).tolist(),
          held_hours=np.quantile(span,[.25,.5,.75]).tolist(),
          trade_hours=np.quantile(durations,[.25,.5,.75]).tolist(),
          best3=float(np.sort(net)[-3:].sum()),
          short=int((days<=45).sum()),short_pp=float(net[days<=45].sum()),
          long=int((days>180).sum()),long_pp=float(net[days>180].sum()))
    for lo,hi,label in [(540,588,'h1'),(588,624,'h2')]:
        part = (first>=lo)&(first<hi)
        out[label] = dict(episodes=int(part.sum()),quarters=int(len(set((first[part]-lo)//3))),
                names=int(len({j for (j,_),v in entries.items() if lo<=m[v[0]//9]<hi})))
    return entries,out


def compare(book,other,first,second):
    m = book['months']
    np.testing.assert_array_equal(other['months'],m)
    np.testing.assert_array_equal(other['state'],book['state'])
    def elements(x,mask):
        cash = (x['main_G'][mask]-x['main_C'][mask]).sum()*100/17
        capital = x['main_P'][mask].sum()/17
        assert capital>0
        return float(cash),float(capital)
    overlap = set(first)&set(second)
    a = book['main_held'].astype(bool)
    b = other['main_held'].astype(bool)
    advantage = [first[key][1]-second[key][1] for key in sorted(overlap)]
    result = dict(common=len(overlap),added=len(first)-len(overlap),removed=len(second)-len(overlap),
           total_common=sum(advantage),top3_common=sum(sorted(advantage)[-3:]),
           held_overlap=float((a&b).sum()/(a|b).sum()),distance=0.,same_buy=len(set(zip(*np.where(
             book['main_fills']==1)))&set(zip(*np.where(other['main_fills']==1)))))
    for lo,hi,label in [(540,588,'h1'),(588,624,'h2')]:
        group = (m>=lo)&(m<hi)
        x,s = elements(book,group)
        y,u = elements(other,group)
        result[label] = dict(delta=x-y,equal=(x/s-y/u)*min(s,u),capital=s,ref_capital=u)
        result['distance'] += abs(s-u)
    return result

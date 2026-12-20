"""Descriptive overlap, no new positions. Signed development lanes only."""
from diagnostics229 import pd,np,HERE,load,dates,halves,fields,net,chain,aligned,by_month,values
from flow4 import THIRD


def stats():
    frame = pd.read_csv(HERE/'CANDIDATES.csv',index_col=0)
    group = frame[frame.current&(frame.series==4)]
    picks = chain(group)[1]
    print('supplement exclusions',*group.index[(group.fail=='K0_bootstrap')&~group.index.isin(picks.index)])
    vectors,shared,active = [],[],[]
    time=dates.astype('datetime64[M]')
    for name in picks.index:
        b=load(int(name[:-1]),fields=fields)
        item,h=b[name[-1]],b['H']
        diff=net(item)-net(h)
        vectors.append(net(item)-net(b['K0']))
        ok = [min(diff[m].sum() for m in halves)>0,
              min(aligned(item,h,m) for m in halves)>0,
              min(by_month(item,h,m)[0] for m in halves)>=12]
        active.append(ok)
        if all(ok):
            shared.append(name)
    print('H net equal months',np.cumprod(active,axis=1).sum(0),*shared)
    group=np.stack(vectors)
    signs = [group[:,m&(time!=np.datetime64(month))].sum((1,2))>0
             for m,month in zip(halves,['2016-10','2021-09'])]
    labels = picks.index[signs[0]&signs[1]]
    assert set(labels)=={'197A','197C','226A'}
    print('both positive without common months',*labels)
    for m in halves:
        months = np.unique(time[m])
        month=np.stack([group[:,time==t].sum((1,2)) for t in months],axis=1)
        stock=group[:,m].sum(1)
        for label,y in [('month',month),('ticker',stock)]:
            v=np.corrcoef(y)
            lower=v[np.tril_indices(len(v),-1)]
            print(label,'correlations',*np.quantile(lower,[0,.5,1]).round(3))
        for t in np.argsort(np.median(month,axis=0))[[0,-1]]:
            a=month[:,t]
            print(str(months[t]),(a>0).sum(),*np.quantile(a,[0,.5,1]).round(3),
                  (month.sum(1)-a>0).sum())
    for tag in ['161C','197A','197C','228C','229B']:
        n=int(tag[:-1])
        z=load(n,THIRD if n==161 else HERE,fields)
        b,h=values(z[tag[-1]]),values(z['H'])
        later = {k:b[k][1]-h[k][1] for k in b.keys()&h.keys() if b[k][0]>h[k][0]}
        total = (net(z[tag[-1]])-net(z['H'])).sum()
        joined = [v for k,v in later.items() if k[1]//9==144]
        print(tag,'later pos sum median without best 3 total without first day',
              len(later),sum(v>0 for v in later.values()),
              *np.round([sum(later.values()),np.median(list(later.values())),
                         total-sum(sorted(later.values())[-3:]),total,total-sum(joined)],3))
        for lo,hi in [(0,1),(2,5),(6,20),(21,2000)]:
            data=[v for k,v in later.items() if lo<=h[k][0]//9-k[1]//9<=hi]
            print('age of H at release',lo,len(data),round(sum(data),3))
    for k in ('K0','K1','H'):
        x=z[k]
        y=net(x).sum(1)
        print(k,'total fee negative idle',round(y.sum(),3),round(x['fee'].sum()*100,3),
              round(y[y<0].sum(),3),np.sum(x['main_P'][-1765:].sum(1)==0))


if __name__=='__main__':
    stats()

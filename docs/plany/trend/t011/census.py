"""Descriptive inventory. No new candidate return or alternative backtest."""
import json
from control import Fixed, T, S, census, np, pd, HERE


def describe(f):
    counts=census(f)
    events=[]
    trade=[]
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        x=f.base[t]
        p=np.r_[0,x[:-1]]
        gain=np.r_[0,np.log(b.c[1:]/b.c[:-1])]
        gap=np.r_[0,np.log(b.o[1:]/b.c[:-1])]
        div=np.log1p(b.div/b.c)
        ch=p-np.r_[0,p[:-1]]
        net=(p*(gain+div)-abs(ch)*.0005)*100/3
        lag=-(gap+div)*ch*100/3
        days=b.cal[b.didx]
        entry=np.maximum.accumulate(np.where(ch>0,np.arange(len(x)),0))
        for i in np.flatnonzero(ch<0):
            a=entry[i]
            trade.append(dict(ticker=t,entry=str(f.labels[t][a-1]),end=str(f.labels[t][i-1]),
                bars=int(i-a),net=float(net[a:i+1].sum()),monthly=bool(f.drop[days[i-1],j])))
        z=pd.DataFrame(dict(day=days,net=net,gap=p*gap*100/3,div=p*div*100/3,
            cost=abs(ch)*.05/3,inside=p*(gain-gap)*100/3,entry_lag=lag*(ch>0),exit_lag=lag*(ch<0)))
        events.append(z.groupby('day').sum().reindex(range(len(f.ds)),fill_value=0))
    daily=sum(events)
    assert np.allclose(daily.net,(f.w.G-f.w.C).mean(axis=1)*100)
    for k,m in [('H1',f.ds.year<2019),('H2',f.ds.year>=2019)]:
        row=m&f.row
        vals=counts[k]
        vals.update(daily[row].sum().to_dict())
        vals['holding_over20d_at_rank_exit']=int((f.drop&row[:,None]&
            (pd.DataFrame(f.held).rolling(20).min().shift(1).values==1)).sum())
        vals['ongoing_channel_at_rank_exit']=int((f.drop&row[:,None]&f.on).sum())
        vals['extra_pp_per_entry']=.614117647058821*(4 if k=='H1' else 3)/vals['n_buys']
        vals['months_abs_rejected']=int(len(f.month[row & (f.seat.sum(1)<3)].unique()))
    trades=pd.DataFrame(trade)
    counts['trades']=trades.groupby('monthly').net.agg(['count','sum','median']).to_dict('index')
    counts['top']=float(trades.net.nlargest(int(np.ceil(len(trades)*.05))).sum())
    counts['all_closed']=float(trades.net.sum())
    counts['exact']=f.error
    return counts

if __name__=='__main__':
    print(json.dumps(describe(Fixed()),indent=2))

from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'t011'))
"""Accounting on saved decisions. Attribution uses no new selections."""
from control import Fixed,np,pd,T,S,evaluate
from metrics import IT,check_peer
import json
import sys


def trades(f,pos):
    cols=['gap','div','intra','fees','lag_in','lag_out','lag_resize','div_basis_next','overnight']
    result=np.zeros((len(f.ds),len(cols)))
    tr=[]
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        x=pos[t]
        p=np.r_[0,x[:-1]]
        prev=np.r_[0,p[:-1]]
        dp=p-prev
        gap=np.r_[0,np.log(b.o[1:]/b.c[:-1])]
        div=np.log1p(b.div/b.c)
        it=np.log(b.c/b.o)
        drag=-dp*(gap+div)
        z=np.column_stack([p*gap,p*div,p*it,abs(dp)*.0005,
            drag*(prev==0),drag*(p==0),drag*((prev*p)>0),prev*(np.log1p(b.div/b.o)-div),p*gap*np.r_[False,b.day[1:]!=b.day[:-1]]])*100/3
        days=b.cal[b.didx]
        for k in range(len(cols)):result[:,k]+=np.bincount(days,z[:,k],minlength=len(f.ds))
        g=(p*(gap+div+it)-abs(dp)*.0005)*100/3
        a=np.flatnonzero((p>0)&(prev==0))
        e=np.flatnonzero((prev>0)&(p==0))
        for i,k in zip(a,np.r_[e,len(p)]):
            active=k==len(p)
            tr.append(dict(ticker=t,entry=str(f.labels[t][i-1]),end='' if active else str(f.labels[t][k-1]),
                bars=int(k-i),weight=float(p[i:k].mean()/3),net=float(g[i:k+1].sum()),
                fees=float(z[i:k+1,3].sum()),exit_monthly=bool(not active and f.reset[days[k-1]] and b.didx[k-1]!=b.didx[k-2])))
    a=pd.DataFrame(tr).sort_values(['end','ticker','entry'])
    v=a[a.end!=''].sort_values('net',ascending=False,kind='stable')
    m=int(np.ceil(len(v)*.05))
    top=v.net.iloc[:m].sum()
    assert abs(a.net.sum()-result[:,:3].sum()+result[:,3].sum())<1e-8
    return a,dict(completed=len(v),open_end=len(a)-len(v),top_n=m,top=top,
        closed=v.net.sum(),top_share=top/v.net.sum(),share_winners=top/v.net[v.net>0].sum(),
        remainder=v.net.iloc[m:].sum(),days_bars_median=v.bars.median(),mean_weight=v.weight.mean(),
        long_180h=v.net[v.bars>180].sum(),**dict(zip(cols,result.sum(axis=0))))


def interval(delta):
    g=np.random.default_rng(20261205)
    n=len(delta)
    i=g.integers(n,size=(2000,(n+19)//20))
    b=((i[:,:,None]+np.arange(20))%n).reshape(2000,-1)[:,:n]
    return np.quantile(delta[b].sum(axis=1)/7,[.025,.975]).tolist()


def describe(f,w,nxt,px,scale,trials,label,d):
    ix=f.row
    ds=f.ds[ix]
    series=IT.port_series(w,ix,f.m.rate)
    z=(w.G-w.C)[ix]*100/17
    pos=w.P[ix]/17
    prev=(f.w.G-f.w.C)[ix]*100/17
    ref=f.w.P[ix]/17
    net=z.sum(axis=1)
    delta=net-prev.sum(axis=1)
    exp=pos.sum(axis=1)
    eq=np.r_[0.,net.cumsum()]
    depth=eq-np.maximum.accumulate(eq)
    bot=int(depth.argmin())
    peak=int(eq[:bot+1].argmax())
    rec=np.flatnonzero(eq[bot:]>=eq[peak])
    tag=lambda k: str(ds[k-1].date()) if k else 'start'
    mate=(f.s4.g_close-f.s4.cost).groupby(f.s4.date).sum().reindex(ds).values*100/17
    both=(mate<0)&(net<0)
    live4=f.s4.pivot(index='date',columns='ticker',values='pos').reindex(index=ds,columns=T).fillna(0).values>0
    similar=(pos>0)&live4
    tau=pd.DataFrame(dict(ticker=T,net=z.sum(axis=0),delta=(z-prev).sum(axis=0),
        exposure_mean=pos.mean(axis=0),drawdown=z[peak:bot].sum(axis=0),
        common_loss_shared=z[both].__mul__(similar[both]).sum(axis=0),
        drop_one_pp_year=(delta.sum()-(z-prev).sum(axis=0))/7))
    tau.to_csv(d/(label+'_stock.csv'),index=False)
    trend=(f.market.pct_change(20,fill_method=None).shift(1)[ix]>0).values
    daily=pd.DataFrame(dict(net=net,delta=delta,expo=exp,common_loss=both,
                     month=ds.strftime('%Y-%m'),regime=trend),index=ds)
    def breakdown(k):
        a=daily.groupby(k).agg({'net':'sum','delta':'sum','expo':'sum','common_loss':'sum'})
        a['rate_per_exp']=a.net/a.expo.replace(0,np.nan)
        return a.fillna(0.).to_dict('index')
    tr,tc=trades(f,px)
    tr.to_csv(d/(label+'_trades.csv'),index=False)
    assert abs(net.sum()-tr.net.sum())<1e-8
    assert abs(tc['lag_in']+tc['lag_out']+tc['lag_resize']+tc['div_basis_next']-((nxt.G-w.G)[ix].sum()*100/17))<1e-8
    ps=IT.dsr(series,trials,scale)
    return dict(trade=tc,months=breakdown('month'),regimes=breakdown('regime'),
        net=net.sum(),portfolio_dd=depth[bot],peak=tag(peak),bottom=tag(bot),
        recovery=tag(bot+int(rec[0])) if len(rec) else None,
        joint=int(both.sum()),neg=int((net<0).sum()),rho4=np.corrcoef(net,mate)[0,1],
        profit_added=z[(ref==0)&(pos>0)].sum(),foregone=prev[(pos==0)&(ref>0)].sum(),shared=(z-prev)[(pos>0)&(ref>0)].sum(),
        cash=100*float((series['tot']-series['net']).sum()),
        exposure=exp.mean(),equal_exposure=net.sum()-prev.sum()*exp.sum()/ref.sum(),
        net_outside_best_year=float(net[ds.year!=daily.groupby(ds.year).net.sum().idxmax()].sum()),
        daily_top5=daily.net.nlargest(int(np.ceil(len(net)*.05))).sum(),dsr=ps,
        interval=interval(delta),omit_min=tau.drop_one_pp_year.min(),omit_max=tau.drop_one_pp_year.max())


def run(n):
    check_peer(n)
    f=Fixed()
    d=HERE/f'R{n}'
    hits=3*(n-50)
    reg=pd.read_csv(HERE.parent/'analiz/inputs/registry.csv')
    trials=list(reg.loc[reg.strat=='S3','sharpe'].dropna())
    for i in range(51,n+1):
        root=HERE if i>=60 else HERE.parent/'t011'
        a=json.loads((root/f'R{i}/result.json').read_text())
        trials.extend(x['metrics']['full']['sharpe'] for x in a.values())
    data={}
    for name in ['base',*a]:
        pos=f.base if name=='base' else np.load(d/(name+'.npz'))
        w,nxt,q=evaluate(f.m,pos)
        if name!='base':
            pd.testing.assert_frame_equal(q,pd.read_parquet(d/(name+'.parquet')),check_exact=True)
        data[name]=describe(f,w,nxt,pos,2907+hits,trials,name,d)
        v=data[name]
        r=data['base']
        t=v['trade']
        dif=lambda k:t[k]-r['trade'][k]
        v['annual_delta']=dict(no_div=(v['net']-r['net']-dif('div'))/7,
            double_fee=(v['net']-r['net']-dif('fees'))/7,
            lag_in=(v['net']-r['net']+dif('lag_in'))/7,
            lag_out=(v['net']-r['net']+dif('lag_out'))/7,
            no_top=(v['net']-r['net']-dif('top'))/7)
        print(name, *(round(x,3) for x in [v['net'],v['profit_added'],v['foregone'],v['equal_exposure'],
            t['top'],t['remainder'],v['portfolio_dd'],v['joint'],v['rho4'],*v['interval']]))
    (d/'detail.json').write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


if __name__=='__main__':run(int(sys.argv[1]))

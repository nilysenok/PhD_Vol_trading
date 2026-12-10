"""Independent auxiliary verification of twelve known centres, no search.

Shared: bounded development market loader, already independently confirmed
saved positions. Own: accounting, series ranking/removal, metrics/formulas.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from c102_provenance import load_market

ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).parent
A=pd.Timestamp('2015-01-01'); B=pd.Timestamp('2021-12-30')
GOALS={'S5':(1.28,1.8,1.9,57.8),'S6':(2.06,3.7,4.7,61.4)}


def accounting(b,position,ticker):
    p=np.asarray(position,float);old=np.r_[0.,p[:-1]]
    o=b.open.to_numpy();c=b.close.to_numpy()
    prior=np.r_[c[0],c[:-1]]
    div=b['div'].to_numpy() if 'div' in b else np.zeros(len(b))
    net=old*np.log(o/prior)+p*np.log(c/o)
    net+=old*np.where(old>0,.87,1)*div-.0005*np.abs(p-old)
    dates=pd.DatetimeIndex(b.vremya).normalize()
    raw=pd.DataFrame({'den':dates,'net':net,'x':np.abs(p),'old':np.abs(old)})
    groups=raw.groupby('den',sort=True)
    days=groups.agg(net=('net','sum'),exp=('x','mean'),carry=('old','first'))
    days['exp']=np.maximum(days.exp,days.carry)
    days['ticker']=ticker
    entries=np.flatnonzero((p!=0)&(old==0));trades=[]
    for start in entries:
        after=np.flatnonzero(p[start:]==0)
        end=start+after[0] if len(after) else len(p)-1
        trades.append(dict(ticker=ticker,vhod=pd.Timestamp(b.vremya.iloc[start]),
            exit=dates[end],rezultat=float(net[start:end+1].sum())))
    return days.reset_index(),trades


def measure(days,rate,a,b):
    d=days[(days.den>=a)&(days.den<=b)]
    net=d.pivot(index='den',columns='ticker',values='net').fillna(0)
    exp=d.pivot(index='den',columns='ticker',values='exp').fillna(0)
    n=len(net);years=((b-a).days+1)/365.25
    cal=np.r_[1.,np.diff(net.index.to_numpy()).astype('timedelta64[D]').astype(float)]
    rf=rate.reindex(net.index).to_numpy()/365*cal
    returns=net.mean(axis=1).to_numpy();exposure=exp.mean(axis=1).to_numpy()
    total=returns+(1-np.minimum(1,exposure))*rf
    std=total.std(ddof=1)
    sharpe=float((total-rf).mean()*np.sqrt(n/years)/std) if std>1e-12 else 0.
    cumulative=net.cumsum();dd=-(cumulative.cummax()-cumulative).max().mean()*100
    active=exp>0
    positive=((net>0)&active).sum()/active.sum().replace(0,np.nan)
    return dict(sharpe_ew=sharpe,dohodnost_pct=float(net.sum().mean()/years*100),
        prosadka_pct=float(dd),dolya_pribylnyh_dnej_pct=float(positive.fillna(0).mean()*100))


def auxiliary(days,trades,rate,strategy):
    m=measure(days,rate,A,B);targets=GOALS[strategy]
    keys=('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
    deviations={k:max(0.,((abs(m[k])-g) if k=='prosadka_pct' else (g-m[k]))/g)
        for k,g in zip(keys,targets)}
    t=pd.DataFrame(trades);t=t[(t.vhod>=A)&(t.vhod<B+pd.Timedelta(days=1))]
    count=min(len(t),max(1,round(.05*len(t)))) if len(t) else 0
    best=t.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable').head(count)
    reduced=days.copy()
    for row in best.itertuples(index=False):
        mask=(reduced.ticker==row.ticker)&(reduced.den==row.exit)
        assert mask.sum()==1
        reduced.loc[mask,'net']-=row.rezultat
    return dict(R1=measure(days,rate,A,pd.Timestamp('2018-12-31'))['sharpe_ew'],
        R2=measure(days,rate,pd.Timestamp('2019-01-01'),B)['sharpe_ew'],
        without_best5=measure(reduced,rate,A,B)['sharpe_ew'],removed_best5=count,
        mera=max(deviations.values()),deviations=deviations)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=BASE/'c100_101_extra_result.json')
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    market=load_market();out={};maximum=0.
    assert max(x.vremya.max() for x in market['bary'].values())<pd.Timestamp('2021-12-31')
    for round_,run in ((100,'02'),(101,'01')):
        expected=json.loads((BASE/f'c{round_}_result.json').read_text())['centres']
        out[str(round_)]={}
        for name,reference in expected.items():
            path=ROOT/f'data/run/diap_c{round_}_author_{run}/{name}_events.parquet'
            events=pd.read_parquet(path);frames=[];trades=[]
            for ticker,b in market['bary'].items():
                e=events[events.ticker==ticker]
                np.testing.assert_array_equal(e.vremya.to_numpy(),b.vremya.to_numpy())
                d,t=accounting(b,e.poz.to_numpy(),ticker);frames.append(d);trades.extend(t)
            actual=auxiliary(pd.concat(frames,ignore_index=True),trades,market['stavka'],name[:2])
            for k,value in actual.items():
                pairs=[(value,reference[k])] if k!='deviations' else [(v,reference[k][j]) for j,v in value.items()]
                for left,right in pairs:
                    delta=abs(left-right);maximum=max(maximum,delta)
                    assert delta<=1e-10,(round_,name,k,left,right)
            out[str(round_)][name]=actual
    result=dict(classification='repeat independent verification, no new trial',
        maximum_absolute_delta=maximum,results=out,
        shared='bounded market loader and independently confirmed saved positions',
        independent='bar accounting, series ranking/removal, all auxiliary formulas')
    destination=args.out
    with destination.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True)
    print('PASS12centres auxiliary maxdelta',maximum)


if __name__=='__main__':main()

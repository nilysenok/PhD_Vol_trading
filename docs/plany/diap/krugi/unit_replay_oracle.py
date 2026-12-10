"""Independent fixed-replay signals/execution/accounting; no market I/O.

Reuses prior independent event definitions, never author adapter functions.
Shared legacy E positions are a declared exception, not independent signals.
"""
import numpy as np
import pandas as pd
import c100_independent as O100
import c101_independent as O101
import c102_independent as O102

START=pd.Timestamp('2015-01-01')
IDS=tuple(f'C{r}:{s}-{n}' for r in (100,101,102) for s in ('S5','S6') for n in (1,2,3))


def positions(b,rule):
    round_,name=rule.split(':')
    if rule not in IDS:
        raise ValueError(rule)
    if round_=='C102':
        return fresh102(b,name)
    raw=(O100 if round_=='C100' else O101).signals(b,name)
    raw=np.asarray(raw,bool)&(pd.DatetimeIndex(b.vremya)>=START)
    p=O100.execute(b,raw,name[:2])
    return dict(position=p,events=raw,ledger=changes(b,p))


def changes(b,p):
    old=np.r_[0.,p[:-1]];idx=np.flatnonzero(old!=p)
    return pd.DataFrame(dict(bar=idx,timestamp=b.vremya.iloc[idx].to_numpy(),
        old_x=old[idx],x=p[idx],delta_x=p[idx]-old[idx],fee=.0005*np.abs(p[idx]-old[idx])))


def fresh102(b,name):
    parameter={'S5-1':1.,'S5-2':1.,'S5-3':1.,'S6-1':1.,'S6-2':.1,'S6-3':.1}[name]
    daily,groups=O102.daily_context(b)
    raw,payload=O102.entry_events(b,name,parameter,daily,groups)
    times=pd.DatetimeIndex(b.vremya);days=times.normalize();minute=times.hour*60+times.minute
    v=b.volume.clip(lower=0).to_numpy();typ=((b.high+b.low+b.close)/3).to_numpy()
    banned=b.zapret_div.to_numpy() if 'zapret_div' in b else np.zeros(len(b),bool)
    p=np.zeros(len(b));x=0.;state=None;pending=None;closed=None;campaigns=[]
    for i,t in enumerate(times):
        if t<START:
            continue
        if state is not None and t>=state['cap']:
            x=0.;state=None;pending=None;closed=days[i]
        elif pending is not None:
            target,signal,params=pending;pending=None
            if target<=x or (days[i]==days[signal] and not banned[i]):
                old=x;x=target
                if old==0 and x>0:
                    state=dict(params);cap=days[i]+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
                    state.update(cap=cap,J=0.,B=0.,blockv=0.,blockpv=0.,blockprev=None,maxV=params['V'])
                    campaigns.append(dict(entry_bar=i,entry=t,cap=cap))
                if old>0 and x==0:
                    state=None;closed=days[i]
        p[i]=x
        if v[i]<=0:
            continue
        if state is not None:
            target=O102.active_decision(state,name,float(b.close.iloc[i]),typ[i],v[i],parameter,x)
            if target!=x and (target<x or 660<=minute[i]<=1070):
                pending=(target,i,None)
        elif raw[i] and days[i]!=closed and 660<=minute[i]<=1070:
            pending=(1/3 if name=='S5-1' else 1.,i,payload[i])
    return dict(position=p,events=raw&(times>=START),ledger=changes(b,p),campaigns=campaigns)


def causal_cut(p,timestamps):
    p=np.asarray(p,float);out=np.zeros(len(p));inherited=False
    for i,t in enumerate(pd.DatetimeIndex(timestamps)):
        if p[i]==0:
            inherited=False
        elif i==0 or p[i-1]==0:
            inherited=t<START
        if t>=START and not inherited:
            out[i]=p[i]
    return out


def book(b,p,ticker):
    p=np.asarray(p,float);old=np.r_[0.,p[:-1]]
    o=b.open.to_numpy();c=b.close.to_numpy();pc=np.r_[c[0],c[:-1]]
    div=b['div'].to_numpy() if 'div' in b else np.zeros(len(b))
    net=old*np.log(o/pc)+p*np.log(c/o)+old*np.where(old>0,.87,1)*div
    delta=np.abs(p-old);net-=.0005*delta
    d=pd.DatetimeIndex(b.vremya).normalize();rows=[]
    for day in d.unique():
        indices=np.flatnonzero(d==day)
        rows.append(dict(ticker=ticker,den=day,net=float(net[indices].sum()),
            eksp=max(float(np.abs(p[indices]).mean()),abs(old[indices[0]])),
            vhody=int(((p[indices]!=0)&(old[indices]==0)).sum()),
            oborot=float(delta[indices].sum()),komissiya=float(.0005*delta[indices].sum())))
    trades=[]
    for start in np.flatnonzero((p!=0)&(old==0)):
        later=np.flatnonzero(p[start:]==0)
        end=start+later[0] if len(later) else len(p)-1
        trades.append(dict(ticker=ticker,vhod=b.vremya.iloc[start],
            vyhod=b.vremya.iloc[end] if len(later) else pd.NaT,
            rezultat=float(net[start:end+1].sum()),ves=float(abs(p[start]))))
    return pd.DataFrame(rows),pd.DataFrame(trades,columns=['ticker','vhod','vyhod','rezultat','ves'])


def remove_best(days,trades,fraction=.05):
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
    t=trades[(trades.vhod>=window[0])&(trades.vhod<window[1]+pd.Timedelta(days=1))]
    k=min(len(t),max(1,round(fraction*len(t)))) if len(t) else 0
    selected=t.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable').head(k)
    out=days.copy()
    for row in selected.itertuples(index=False):
        end=row.vyhod.normalize() if pd.notna(row.vyhod) else days.loc[days.ticker==row.ticker,'den'].max()
        mask=(out.ticker==row.ticker)&(out.den==end)
        assert mask.sum()==1
        out.loc[mask,'net']-=row.rezultat
    return out,k


def control(market,description):
    """Shared frozen E child positions; independent cut/book/weighted W5."""
    import c_dvizhok as E
    import c_portfel as CP
    import c_variant as V
    op=V.normalizovat(description)
    child_ops=CP.uchastniki(op) if op.get('portfel') else [op]
    child=[]
    for sub in child_ops:
        p,_,_=E._odin(market,sub)
        child.append(p)
    scale=op['razmer']/len(child) if op.get('portfel') else 1.
    output={};frames=[];trades=[];component=[];fee_child=net_child=0.
    for ticker,b in market['bary'].items():
        aggregate=sum((p[ticker]*scale for p in child),np.zeros(len(b)))
        cut=causal_cut(aggregate,b.vremya);allowed=cut!=0
        output[ticker]=cut
        day,_=book(b,cut,ticker);frames.append(day)
        for index,p in enumerate(child):
            path=np.where(allowed,p[ticker],0.)
            d,t=book(b,path,ticker)
            if not t.empty:
                t['rezultat']*=scale;t['ves']*=scale;t['component']=index
                trades.append(t)
            fee_child+=float(d.komissiya.sum())*scale
            net_child+=float(d.net.sum())*scale
            component.append(dict(ticker=ticker,component=index,position=path,weight=scale))
    days=pd.concat(frames,ignore_index=True)
    journal=pd.concat(trades,ignore_index=True) if trades else pd.DataFrame(columns=['ticker','vhod','vyhod','rezultat','ves','component'])
    saving=fee_child-float(days.komissiya.sum())
    assert np.isclose(float(days.net.sum())-net_child,saving,atol=1e-9,rtol=0)
    return dict(positions=output,dni=days,sdelki=journal,components=component,
        reconciliation=dict(aggregate_net=float(days.net.sum()),component_net=net_child,
            aggregate_fees=float(days.komissiya.sum()),component_fees=fee_child,
            netting_saving=saving))

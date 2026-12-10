"""Independent C102 positions; no author simulation imported here."""
import numpy as np
import pandas as pd
from c101_independent import daily_context


def entry_events(b,name,h,daily,groups):
    raw=np.zeros(len(b),bool);payload={}
    for day,g in groups:
        idx=groups.indices[day];r=daily.loc[day]
        if not (np.isfinite(r.A) and r.A>0 and np.isfinite(r.Q0) and r.Q0>0):continue
        v=g.volume.clip(lower=0).to_numpy();C=g.close.to_numpy()
        p=((g.high+g.low+g.close)/3).to_numpy();Q=np.cumsum(v)
        VW=np.divide(np.cumsum(v*p),Q,out=np.full(len(g),np.nan),where=Q>0)
        count=np.cumsum(v>0);ready=(count>=7)&(np.r_[0,count[:-1]]>=6)
        R=2*r.P-daily.low.shift().loc[day];L=2*r.P-daily.high.shift().loc[day]
        z=L+2*(R-L)/3;step=h*(R-L)/3
        event=np.zeros(len(g),bool)
        if name=='S5-1' and step>0:event=C<=z
        elif name.startswith('S5'):event[1:]=(C[:-1]<=R)&(C[1:]>R)
        elif name=='S6-2':
            minv=np.minimum.accumulate(np.where(Q>0,VW,np.inf))
            event=(VW-minv>=h*r.A)&ready
        else:event[1:]=(C[:-1]<=VW[:-1])&(C[1:]>VW[1:])&ready[1:]
        hits=np.flatnonzero(event&(v>0))
        if len(hits):
            j=hits[0];i=idx[j];raw[i]=True
            payload[i]={'Q':r.Q0*h,'A':r.A,'Z':R,'L':L,'U':R,'gridZ':z,'H':step,
                        'sumv':Q[j],'sumpv':np.dot(v[:j+1],p[:j+1]),'V':VW[j]}
    return raw,payload


def active_decision(s,name,close,typ,vol,h,x):
    if name=='S5-1':
        k=int(round(3*x));z=s['gridZ'];step=s['H']
        if k==3:return 2/3 if close>=z-step else x
        if close>=z-(k-2)*step:return (k-1)/3
        if close<=z-k*step:return (k+1)/3
    elif name in ('S5-2','S6-1'):
        s['J']+=vol
        if name=='S5-2':return 0. if s['J']>=s['Q'] else x
        return max(0.,1-s['J']/s['Q'])
    elif name=='S5-3':
        s['B']+=np.clip((s['Z']-close)/s['A'],0,1)
        if s['B']>=h:return 0.
    elif name=='S6-2':
        s['sumv']+=vol;s['sumpv']+=typ*vol
        V=s['sumpv']/s['sumv'];s['maxV']=max(s['maxV'],V)
        if s['maxV']-V>=h*s['A']:return 0.
    elif name=='S6-3':
        s['blockv']+=vol;s['blockpv']+=typ*vol
        if s['blockv']>=s['Q']:
            V=s['blockpv']/s['blockv'];previous=s['blockprev']
            s['blockprev']=V;s['blockv']=s['blockpv']=0.
            if previous is not None and V<previous:return 0.
    return x


def simulate(b,name,parameter=None):
    defaults={'S5-1':1.,'S5-2':1.,'S5-3':1.,'S6-1':1.,'S6-2':.1,'S6-3':.1}
    h=defaults[name] if parameter is None else parameter
    daily,groups=daily_context(b);raw,parameters=entry_events(b,name,h,daily,groups)
    times=pd.DatetimeIndex(b.vremya);days=times.normalize();minutes=times.hour*60+times.minute
    V=b.volume.clip(lower=0).to_numpy();T=((b.high+b.low+b.close)/3).to_numpy();C=b.close.to_numpy()
    ban=b.zapret_div.to_numpy() if 'zapret_div' in b else np.zeros(len(b),bool)
    position=np.zeros(len(b));x=0.;state=None;pending=None;closed=None;ledger=[]
    for i in range(len(b)):
        if state is not None and times[i]>=state['cap']:
            old=x;x=0.;ledger.append((i,old,x,'cap'));state=None;pending=None;closed=days[i]
        elif pending is not None:
            target,signal,params=pending;pending=None
            increase=target>x
            permitted=not increase or (days[i]==days[signal] and not ban[i])
            if permitted:
                old=x;x=target
                if old==0 and x>0:
                    state=dict(params);state.update(cap=days[i]+pd.offsets.BDay(6)+pd.Timedelta(hours=10),J=0.,B=0.,blockv=0.,blockpv=0.,blockprev=None,maxV=params['V'])
                if old!=x:ledger.append((i,old,x,'pending'))
                if x==0 and old>0:state=None;closed=days[i]
        position[i]=x
        if V[i]<=0:continue
        if state is not None:
            target=active_decision(state,name,C[i],T[i],V[i],h,x)
            if target!=x and (target<x or 660<=minutes[i]<=1070):pending=(target,i,None)
        elif raw[i] and days[i]!=closed and 660<=minutes[i]<=1070:
            pending=(1/3 if name=='S5-1' else 1.,i,parameters[i])
    return {'position':position,'ledger':ledger}


def series(b,p,ticker):
    prev=np.r_[0.,p[:-1]];pc=np.r_[np.nan,b.close.to_numpy()[:-1]]
    O=b.open.to_numpy();C=b.close.to_numpy();net=np.zeros(len(b))
    active=prev!=0;net[active]=prev[active]*np.log(O[active]/pc[active])
    active=p!=0;net[active]+=p[active]*np.log(C[active]/O[active])
    if 'div' in b:net+=prev*np.where(prev>0,.87,1)*b['div'].to_numpy()
    net-=.0005*np.abs(p-prev)
    starts=np.flatnonzero((p!=0)&(prev==0));ends=np.flatnonzero((p==0)&(prev!=0))
    rows=[]
    for k,start in enumerate(starts):
        end=ends[k] if k<len(ends) else len(b)-1
        rows.append(dict(ticker=ticker,entry=b.vremya.iloc[start],
                         endday=b.vremya.iloc[end].normalize(),profit=float(net[start:end+1].sum())))
    return rows


def extra_metrics(days,trade_rows,market,base,strategy,window):
    import c_pokazateli as P
    result={}
    result['R1']=P.pokazateli(days,market['stavka'],(window[0],pd.Timestamp('2018-12-31')),market['bumagi'])['sharpe_ew']
    result['R2']=P.pokazateli(days,market['stavka'],(pd.Timestamp('2019-01-01'),window[1]),market['bumagi'])['sharpe_ew']
    eligible=[t for t in trade_rows if window[0]<=t['entry']<window[1]+pd.Timedelta(days=1)]
    k=min(len(eligible),max(1,round(.05*len(eligible)))) if eligible else 0
    best=sorted(eligible,key=lambda t:(-t['profit'],t['entry'],t['ticker']))[:k]
    totals={}
    for t in best:
        key=(t['ticker'],t['endday']);totals[key]=totals.get(key,0.)+t['profit']
    reduced=days.copy()
    reduced['net']=[v-totals.get((tk,day),0.) for tk,day,v in reduced[['ticker','den','net']].itertuples(index=False,name=None)]
    result['without_best5']=P.pokazateli(reduced,market['stavka'],window,market['bumagi'])['sharpe_ew']
    result['removed_best5']=k
    targets={'S5':(1.28,1.8,1.9,57.8),'S6':(2.06,3.7,4.7,61.4)}[strategy]
    keys=['sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct']
    result['deviations']={}
    for key,target in zip(keys,targets):
        d=(abs(base[key])-target)/target if key=='prosadka_pct' else (target-base[key])/target
        result['deviations'][key]=max(0.,d)
    result['mera']=max(result['deviations'].values())
    return result


def main():
    import argparse,json,sys,hashlib
    from pathlib import Path
    root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'scripts/diap'))
    import c_pokazateli as P
    from c102_provenance import load_market
    from c99x_independent import book
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--author',required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    market=load_market();assert max(b.vremya.max() for b in market['bary'].values())<pd.Timestamp('2021-12-31')
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'));own={};hashes={}
    for strategy in ('S5','S6'):
        for n in (1,2,3):
            name=f'{strategy}-{n}';frames=[];trades=[];hashes[name]={}
            for ticker,b in market['bary'].items():
                pos=simulate(b,name)['position']
                np.save(out/f'{name}_{ticker}_position.npy',pos)
                hashes[name][ticker]=hashlib.sha256(pos.astype('<f8').tobytes()).hexdigest()
                f=book(b,pos,.0005);f['ticker']=ticker;frames.append(f);trades+=series(b,pos,ticker)
            days=pd.concat(frames,ignore_index=True);days.to_parquet(out/f'{name}_days.parquet')
            met=P.pokazateli(days,market['stavka'],window,market['bumagi'])
            own[name]={k:float(met[k]) for k in P.KLYUCHI}
            rp=P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
            own[name]['years']={str(y):P.srez_goda(rp,pd.Timestamp(f'{y}-01-01'),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
            own[name].update(extra_metrics(days,trades,market,own[name],strategy,window))
            (out/f'{name}_metrics.json').write_text(json.dumps(own[name],indent=2))
            print(name,own[name],flush=True)
    (out/'independent.json').write_text(json.dumps(own,indent=2))
    other=json.loads(Path(args.author).read_text())['centres'];mx=0.
    for name in own:
        assert hashes[name]==other[name]['position_sha256'],(name,'position arrays differ')
        for key,value in own[name].items():
            pairs=[(value,other[name][key])] if not isinstance(value,dict) else [(v,other[name][key][k]) for k,v in value.items()]
            for a,b in pairs:
                assert np.isclose(a,b,rtol=0,atol=1e-9),(name,key,a,b)
                mx=max(mx,abs(a-b))
    print('PASS C102 all102position arrays, main+years+R1/R2+mera+without5, maxdelta',mx,flush=True)


if __name__=='__main__':main()

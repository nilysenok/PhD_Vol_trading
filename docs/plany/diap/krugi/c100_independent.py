"""Independent C100 event definitions. No imports from author's signals."""
import numpy as np
import pandas as pd


def signals(b, name):
    t = pd.DatetimeIndex(b.vremya)
    d = t.normalize()
    groups = b.assign(day=d).groupby('day', sort=True)
    daily = groups.agg(high=('high','max'), low=('low','min'), close=('close','last'), volume=('volume','sum'))
    h,l,c = daily.high,daily.low,daily.close
    pp = (h+l+c)/3
    levels = pd.DataFrame({'r1':2*pp-l,'r2':pp+h-l,'r3':h+2*(pp-l)}).shift(1)
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    tr.iloc[0] = np.nan
    atr = tr.rolling(20,min_periods=20).mean().shift()
    q = daily.volume.rolling(20,min_periods=20).median().shift()/10
    out = np.zeros(len(b),dtype=bool)
    history = {}
    for dayno,(day,g) in enumerate(groups):
        idx = np.flatnonzero(d==day)
        C=g.close.to_numpy(); O=g.open.to_numpy(); V=g.volume.to_numpy()
        TP=(g.high.to_numpy()+g.low.to_numpy()+C)/3
        a = atr.loc[day]
        # All six rules need completed daily history by contract.
        ready = np.isfinite(a)
        slot = (t[idx].hour*60+t[idx].minute).to_numpy()
        if ready and name=='S5-1':
            threshold=q.loc[day]; acc=0.;last=None
            for j in range(len(idx)):
                acc+=V[j]
                if acc>=threshold and threshold>0:
                    if last is not None and last<=levels.loc[day,'r3']<C[j] and V[j]>0:out[idx[j]]=True
                    last=C[j];acc=0.
        elif ready and name=='S5-2':
            candidates=[]
            for k in range(max(0,dayno-5),dayno-1):
                level=levels.iloc[k].r2
                if level>O[0] and (daily.close.iloc[k+1:dayno]<level).all():candidates.append(level)
            if candidates:
                z=min(candidates)
                cross=(C[1:]>z)&(C[:-1]<=z)&(V[1:]>0)
                hits=np.flatnonzero(cross)
                if len(hits):out[idx[hits[0]+1]]=True
        elif ready and name=='S5-3' and dayno:
            prev=b.loc[d==daily.index[dayno-1]]
            lo,hi=prev.low.min(),prev.high.max()
            if hi>lo:
                typ=(prev.high+prev.low+prev.close)/3
                bins=np.minimum(9,np.maximum(0,((typ-lo)/(hi-lo)*10).astype(int)))
                totals=np.bincount(bins,weights=prev.volume,minlength=10)
                poc=lo+(np.argmax(totals)+.5)*(hi-lo)/10
                level=levels.loc[day,'r1']
                if daily.close.iloc[dayno-1]<poc:
                    out[idx[1:]]=(C[:-1]<=level)&(C[1:]>level)&(C[1:]>poc)&(V[1:]>0)
        elif ready and name=='S6-1':
            med=np.full(len(idx),np.nan); vwap=np.full(len(idx),np.nan)
            for j in range(len(idx)):
                order=np.argsort(C[:j+1],kind='stable'); weights=V[:j+1][order]
                if weights.sum()>0:
                    med[j]=C[:j+1][order][np.searchsorted(np.cumsum(weights),weights.sum()/2)]
                    vwap[j]=np.dot(TP[:j+1],V[:j+1])/V[:j+1].sum()
            out[idx[1:]]=(C[:-1]<=med[:-1])&(C[1:]>med[1:])&((vwap[1:]-med[1:])>=.1*a)&(V[1:]>0)
        elif ready and name=='S6-2':
            anchor=None; prevwap=np.nan
            for j in range(len(idx)):
                past=[v for n,v in history.get(int(slot[j]),[]) if n>=dayno-20]
                if anchor is None and len(past)>=20 and V[j]>3*np.median(past[-20:]):anchor=j
                if anchor is not None:
                    vv=V[anchor:j+1].sum();now=np.dot(TP[anchor:j+1],V[anchor:j+1])/vv if vv else np.nan
                    if j>=anchor+2 and C[j-1]<=prevwap and C[j]>now and V[j]>0:
                        out[idx[j]]=True;break
                    prevwap=now
        elif ready and name=='S6-3':
            upw=downw=ups=downs=0.;nu=nd=0;prevmax=np.nan;prevready=False
            for j in range(len(idx)):
                if V[j]>0:
                    if C[j]>O[j]:ups+=C[j]*V[j];upw+=V[j];nu+=1
                    if C[j]<O[j]:downs+=C[j]*V[j];downw+=V[j];nd+=1
                nowready=nu>=3 and nd>=3
                if nowready:
                    up,down=ups/upw,downs/downw;now=max(up,down)
                    if prevready and C[j-1]<=prevmax and C[j]>now and up-down>.1*a and V[j]>0:
                        out[idx[j]]=True;break
                    prevmax=now
                prevready=nowready
        for s,v in zip(slot,V):history.setdefault(int(s),[]).append((dayno,v))
    return out


def execute(b, raw, strategy):
    t=pd.DatetimeIndex(b.vremya);days=t.normalize(); unique=days.unique()
    dayno=unique.get_indexer(days);minute=t.hour*60+t.minute
    banned=b.zapret_div.to_numpy() if 'zapret_div' in b else np.zeros(len(b),bool)
    p=np.zeros(len(b));held=False;entryday=-1;used=set()
    deadline=630 if strategy=='S5' else 610
    for i in range(len(b)):
        if held and dayno[i]>entryday:
            if dayno[i]>entryday+1 or minute[i]>=deadline:held=False
        if not held and i and p[i-1]==0 and raw[i-1] and dayno[i-1]==dayno[i] and 660<=minute[i-1]<=1070:
            if dayno[i] not in used and not banned[i]:
                held=True;entryday=dayno[i];used.add(entryday)
        p[i]=float(held)
    return p


def main():
    import argparse,json,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[4]
    sys.path.insert(0,str(root/'scripts/diap'))
    import c_dannye as D
    import c_pokazateli as P
    from c99x_independent import book
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--author')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    market=D.zagruzit('razrabotka','M10',kesh=False)
    assert max(x.vremya.max() for x in market['bary'].values())<pd.Timestamp('2021-12-31')
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
    results={}; own={}
    for strategy in ('S5','S6'):
        for n in (1,2,3):
            name=f'{strategy}-{n}';frames=[];own[name]={}
            for ticker,b in market['bary'].items():
                raw=signals(b,name);position=execute(b,raw,strategy)
                own[name][ticker]=(raw,position)
                frame=book(b,position,.0005);frame['ticker']=ticker;frames.append(frame)
            days=pd.concat(frames,ignore_index=True)
            metrics=P.pokazateli(days,market['stavka'],window,market['bumagi'])
            results[name]={k:float(metrics[k]) for k in P.KLYUCHI}
            rp=P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
            results[name]['years']={str(y):P.srez_goda(rp,pd.Timestamp(f'{y}-01-01'),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
            print(name,results[name],flush=True)
    (out/'independent.json').write_text(json.dumps(results,indent=2))
    # Inspect author's signals only after own entire computation.
    import c100_signals as author
    for name in own:
        for ticker,b in market['bary'].items():
            raw,position=own[name][ticker];araw=author.signals(b,name)
            if not np.array_equal(raw,araw):
                diff=np.flatnonzero(raw!=araw)
                raise AssertionError((name,ticker,'signals',len(diff),str(b.vremya.iloc[diff[0]]),raw[diff[0]],araw[diff[0]]))
            np.testing.assert_array_equal(position,author.execute(b,araw,name[:2]))
    if args.author:
        comparison=json.loads(Path(args.author).read_text())['centres']
        for name,metrics in results.items():
            for k,value in metrics.items():
                if k=='years':
                    for year,v in value.items():
                        assert np.isclose(v,comparison[name]['years'][year],atol=1e-10,rtol=0),(name,k,year)
                else:
                    assert np.isclose(value,comparison[name][k],atol=1e-10,rtol=0),(name,k,value,comparison[name][k])
    print('PASS six independently generated signals and executed positions, all17tickers',flush=True)


if __name__=='__main__':
    main()

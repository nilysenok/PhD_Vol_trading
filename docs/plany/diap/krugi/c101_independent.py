"""Independent C101 formulas; no author signal code imported until comparison."""
import numpy as np
import pandas as pd
from c100_independent import execute


def daily_context(b):
    groups=b.assign(day=pd.DatetimeIndex(b.vremya).normalize()).groupby('day',sort=True)
    daily=groups.agg(high=('high','max'),low=('low','min'),close=('close','last'))
    daily['volume']=groups.volume.apply(lambda x:x.clip(lower=0).sum())
    h,l,c=daily.high,daily.low,daily.close
    pp=(h.shift()+l.shift()+c.shift())/3
    bc=(h.shift()+l.shift())/2;tc=2*pp-bc
    daily['P']=pp;daily['B']=np.minimum(bc,tc);daily['T']=np.maximum(bc,tc)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    tr.iloc[0]=np.nan
    daily['A']=tr.rolling(20,min_periods=20).mean().shift()
    daily['Q0']=daily.volume.rolling(20,min_periods=20).median().shift()
    daily['D']=(daily.B-daily['T'].shift())/daily.A
    return daily,groups


def s5_feature(g,row,name,threshold):
    close=g.close.to_numpy();v=g.volume.clip(lower=0).to_numpy();out=np.zeros(len(g),bool)
    if name=='S5-1':
        z=np.cumsum(v*np.sign(close-row.P))/row.Q0
        out[1:]=(z[:-1]<=threshold)&(z[1:]>threshold)
        # Cross requires the previous actual bar of the same day.
    elif name=='S5-2' and row.B<row['T']:
        accepted=False;total=0.
        for j in range(len(g)):
            if v[j]<=0:continue
            if not accepted:
                if row.B<=close[j]<=row['T']:total+=v[j]
                if total/row.Q0>=threshold:accepted=True
            elif close[j]<row.B:break
            elif close[j]>row['T']:
                out[j]=True;break
    return out


def s6_feature(g,row,name):
    v=g.volume.clip(lower=0).to_numpy();p=((g.high+g.low+g.close)/3).to_numpy()
    c=g.close.to_numpy();a=row.A;q0=row.Q0
    values=np.zeros(len(g));count=np.cumsum(v>0);Q=np.cumsum(v)
    wp=np.cumsum(p*v);W=np.divide(wp,Q,out=np.zeros(len(g)),where=Q>0)
    if name=='S6-1':values=np.cumsum(np.clip((c-W)/a,-1,1)*v)/q0
    for j in range(len(g)):
        if Q[j]<=0:continue
        if name=='S6-2':
            before=np.r_[0,np.cumsum(v[:j])]
            early=np.minimum(v[:j+1],np.maximum(0,Q[j]/2-before))
            late=v[:j+1]-early
            values[j]=(np.dot(late,p[:j+1])-np.dot(early,p[:j+1]))/(Q[j]/2)/a
        if name=='S6-3':
            values[j]=np.dot(v[:j+1],np.clip((p[:j+1]-W[j])/a,-1,1)**3)/Q[j]
    return values,count


def signals(b,name,parameter=None):
    defaults={'S5-1':.15,'S5-2':.10,'S5-3':0.,'S6-1':.02,'S6-2':.10,'S6-3':.005}
    threshold=defaults[name] if parameter is None else parameter
    daily,groups=daily_context(b);out=np.zeros(len(b),bool);indices=groups.indices
    for n,(day,g) in enumerate(groups):
        idx=indices[day]
        row=daily.loc[day]
        if not (np.isfinite(row.A) and row.A>0 and np.isfinite(row.Q0) and row.Q0>0):continue
        v=g.volume.to_numpy();raw=np.zeros(len(g),bool)
        if name in ('S5-1','S5-2'):raw=s5_feature(g,row,name,threshold)
        elif name=='S5-3' and n and daily.D.iloc[n-1]<=threshold<row.D:
            minute=g.vremya.dt.hour*60+g.vremya.dt.minute
            raw=(minute>=660)&(minute<=1070)
            raw=raw.to_numpy()
        elif name.startswith('S6'):
            f,count=s6_feature(g,row,name)
            raw[1:]=(f[:-1]<=threshold)&(f[1:]>threshold)&(count[1:]>=6)&(count[:-1]>=6)
        hits=np.flatnonzero(raw&(v>0))
        if len(hits):out[idx[hits[0]]]=True
    return out


def main():
    import argparse,json,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'scripts/diap'))
    import c_dannye as D
    import c_pokazateli as P
    from c99x_independent import book
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--author',required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    market=D.zagruzit('razrabotka','M10',kesh=False)
    assert max(x.vremya.max() for x in market['bary'].values())<pd.Timestamp('2021-12-31')
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'));own={};results={}
    for strategy in ('S5','S6'):
        for n in (1,2,3):
            name=f'{strategy}-{n}';frames=[];own[name]={}
            for ticker,b in market['bary'].items():
                raw=signals(b,name);position=execute(b,raw,strategy)
                own[name][ticker]=(raw,position)
                f=book(b,position,.0005);f['ticker']=ticker;frames.append(f)
            days=pd.concat(frames,ignore_index=True)
            met=P.pokazateli(days,market['stavka'],window,market['bumagi'])
            results[name]={k:float(met[k]) for k in P.KLYUCHI}
            rp=P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
            results[name]['years']={str(y):P.srez_goda(rp,pd.Timestamp(f'{y}-01-01'),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
            print(name,results[name],flush=True)
    (out/'independent.json').write_text(json.dumps(results,indent=2))
    import c101_signals as author
    for name in own:
        for ticker,b in market['bary'].items():
            raw,position=own[name][ticker];araw=author.signals(b,name)
            if not np.array_equal(raw,araw):
                diff=np.flatnonzero(raw!=araw)
                raise AssertionError((name,ticker,'signals',len(diff),str(b.vremya.iloc[diff[0]]),raw[diff[0]],araw[diff[0]]))
            np.testing.assert_array_equal(position,author.execute(b,araw,name[:2]))
    comparison=json.loads(Path(args.author).read_text())['centres'];mx=0.
    for name,m in results.items():
        for k,value in m.items():
            pairs=[(value,comparison[name][k])] if k!='years' else [(v,comparison[name][k][y]) for y,v in value.items()]
            for a,b in pairs:
                assert np.isclose(a,b,atol=1e-10,rtol=0),(name,k,a,b)
                mx=max(mx,abs(a-b))
    print('PASS C101 own six signals/execution/book all17tickers; max metric delta',mx,flush=True)


if __name__=='__main__':main()

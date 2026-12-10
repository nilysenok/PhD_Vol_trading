"""Independent C103 events, labels, causal estimators and next-open positions."""
import numpy as np
import pandas as pd
import c103_independent_models as M


def ready(d):return np.isfinite(d.atr20) and d.atr20>0 and np.isfinite(d.vol20) and d.vol20>0


def event(b,i,target,lower,eligible=True,six=False,hourly=False):
    t=b.vremya.iloc[i]
    return dict(signal_bar=i,signal_time=t+pd.Timedelta(minutes=10),target=target,lower=lower,
                eligible=bool(eligible),six_close=six,hourly=hourly,
                expected_entry=t.floor('h')+pd.Timedelta(hours=1) if hourly else pd.NaT,
                cap=t.floor('h')+pd.Timedelta(hours=2) if hourly else t.normalize()+pd.Timedelta(hours=18))


def passage(ctx,N):
    b=ctx['bars'];rows=[];labels=[];fits=[]
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day]
        if day.weekday()>=5 or not np.isfinite([d.P,d.S1,d.S2]).all():continue
        idx=g.index.to_numpy();hits=np.flatnonzero((g.close.shift()>d.S1)&(g.close>d.S2)&(g.close<=d.S1)&(g.volume>0)&(g.minute<1080))
        if not len(hits):continue
        i=int(idx[hits[0]]);p,j=M.bernoulli(labels,b.vremya.iloc[i]+pd.Timedelta(minutes=10),N)
        fits.append(dict(j,signal_bar=i,p_hat=p,fit_time=b.vremya.iloc[i]+pd.Timedelta(minutes=10)))
        C=b.close.iloc[i];gain=np.log(d.P/C) if d.P>0 and C>0 else np.nan
        loss=np.log(C/d.S2) if d.S2>0 and C>0 else np.nan
        ok=ready(d) and p is not None and gain>0 and loss>0 and p*gain-(1-p)*loss>.0015
        rows.append(event(b,i,d.P,d.S2,ok,six=True))
        deadline=day+pd.Timedelta(hours=18);count=len(labels)
        for k in range(i+1,min(len(b),i+7)):
            end=b.vremya.iloc[k]+pd.Timedelta(minutes=10)
            if b.den.iloc[k]!=day or end>deadline:
                labels.append(dict(label_end=deadline,win=False,signal_bar=i));break
            hit=b.volume.iloc[k]>0 and (b.close.iloc[k]>=d.P or b.close.iloc[k]<=d.S2)
            if hit or k-i==6 or end>=deadline:
                labels.append(dict(label_end=min(end,deadline),win=bool(hit and b.close.iloc[k]>=d.P),signal_bar=i));break
        if len(labels)==count and b.vremya.iloc[-1]+pd.Timedelta(minutes=10)>=deadline:
            labels.append(dict(label_end=deadline,win=False,signal_bar=i))
    return rows,fits,labels


def round_events(ctx,beta):
    b=ctx['bars'];events=[]
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day]
        if day.weekday()>=5 or not ready(d) or not np.isfinite(d['close']) or d['close']<=0:continue
        decade=int(np.floor(np.log10(d['close'])))
        grid=sorted(a*10.**k for k in range(decade-2,decade+2) for a in (1,2,2.5,5))
        G=min(grid,key=lambda x:(abs(x-d.S1),x))
        if abs(G-d.S1)>.1*d.atr20:continue
        armed=None
        for i in g.index:
            if armed is None:
                if b.volume.iloc[i]>0 and b.close.iloc[i]<G-beta*d.atr20:armed=i
            elif i>armed:
                if b.volume.iloc[i]>0 and b.close.iloc[i]>G:
                    events.append(event(b,i,d.P,G-.25*d.atr20,d.P>b.close.iloc[i]));break
                if i-armed>=6:break
    return events,[],[]


def impact(ctx,a):
    b=ctx['bars'];std=b[(b.minute>=600)&(b.minute<1140)&(b.vremya.dt.weekday<5)]
    blocks=M.blocks(std,30);events=[]
    if blocks.empty:return [],[],[]
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day]
        if day.weekday()>=5 or not ready(d):continue
        cells=blocks[blocks.start.dt.normalize()==day];armed=None
        for n in range(1,len(cells)):
            A,B=cells.iloc[n-1],cells.iloc[n]
            if B.start!=A.end or not(A.q>0 and B.q>0 and A.r<0 and B.r<0):continue
            i=int(B.bar)
            if b.volume.iloc[i]>0 and B.q>=A.q and -B.r/B.q<=a*(-A.r/A.q) and d.S1<=b.close.iloc[i]<d.P:
                armed=i;break
        if armed is None:continue
        for i in range(armed+1,min(len(b),armed+4)):
            if b.den.iloc[i]!=day:break
            if b.volume.iloc[i]>0:
                if b.close.iloc[i]<=d.S2:break
                if b.close.iloc[i]>b.close.iloc[i-1]:events.append(event(b,i,d.P,d.S2));break
    return events,[],[]


def phase(ctx,beta):
    b=ctx['bars'];events=[]
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day]
        if day.weekday()>=5 or not ready(d) or not d.opening<d.previous_close-.1*d.atr20:continue
        total=weighted=0.;last=np.nan
        for i in g.index:
            if b.minute.iloc[i]<630:continue
            v=max(0,b.volume.iloc[i]);p=(b.high.iloc[i]+b.low.iloc[i]+b.close.iloc[i])/3
            total+=v;weighted+=p*v;now=weighted/total if total>0 else np.nan
            if v>0 and last<=d.opening and now>d.opening+beta*d.atr20:
                lower=d.opening-.25*d.atr20;events.append(event(b,i,d.previous_close,lower,lower<b.close.iloc[i]<d.previous_close));break
            last=now
    return events,[],[]


def models(ctx,name,theta):
    b=ctx['bars'];h=ctx['hours'].copy();fits=[];events=[];seen=set()
    if h.empty:return [],[],[]
    h['interaction']=h.r*h.v
    h['N']=[ctx['days'].loc[x.normalize(),'previous_N'] for x in h.start]
    h['D']=[ctx['days'].loc[x.normalize(),'previous_D'] for x in h.start]
    h['features_defined']=h.volume_ready if name=='S6-1' else [ctx['days'].loc[x.normalize(),'phase_defined'] for x in h.start]
    cols=['r','interaction'] if name=='S6-1' else ['N','D','z']
    samples=h[(h.q>0)&h.features_defined]
    for _,r in h.iterrows():
        if r.q<=0 or not r.features_defined:continue
        coef,j=M.fit_ols(samples,r.start,r.end,cols);i=int(r.bar);day=r.start.normalize()
        fits.append(dict(j,signal_bar=i,fit_time=r.end))
        if coef is None or not r.last_positive:continue
        mu=float(np.dot(np.r_[1.,r[cols].to_numpy(float)],coef))
        if day.weekday()>=5 or day in seen or not mu>theta or (name=='S6-1' and not r.z<0):continue
        seen.add(day);events.append(event(b,i,np.nan,np.nan,ready(ctx['days'].loc[day]),hourly=True))
    return events,fits,h.to_dict('records')


def generate(raw,name,parameter=None,context=None):
    defaults={'S5-1':.05,'S5-2':60,'S5-3':.5,'S6-1':.0015,'S6-2':.05,'S6-3':.0015}
    p=defaults[name] if parameter is None else parameter;ctx=M.prepare(raw) if context is None else context
    fn={'S5-1':round_events,'S5-2':passage,'S5-3':impact,'S6-2':phase}
    data=fn[name](ctx,p) if name in fn else models(ctx,name,p)
    return dict(events=pd.DataFrame(data[0]),fits=pd.DataFrame(data[1]),labels=pd.DataFrame(data[2]))


def execute(raw,events):
    b=raw.copy().reset_index(drop=True);t=pd.DatetimeIndex(b.vremya);days=t.normalize();minutes=t.hour*60+t.minute
    lookup={} if events.empty else {int(e['signal_bar']):e for e in events.to_dict('records')}
    ban=b.zapret_div.to_numpy(bool) if 'zapret_div' in b else np.zeros(len(b),bool)
    pos=np.zeros(len(b));held=False;pending=None;current=None;closed=None
    for i in range(len(b)):
        if held and t[i]>=current['cap']:held=False;closed=days[i];pending=None
        elif pending:
            kind,signal,e=pending
            if kind=='exit' and held:held=False;closed=days[i]
            elif kind=='entry' and not held and closed!=days[i]:
                valid=days[i]>=pd.Timestamp('2015-01-01') and e['eligible'] and days[i]==days[signal] and days[i].weekday()<5 and 660<=minutes[signal]<=1070 and not ban[i]
                valid=valid and (t[i]==e['expected_entry'] if e['hourly'] else t[i]<e['cap'])
                if valid:held=True;current=e
        pending=None;pos[i]=float(held)
        if held and not current['hourly']:
            barrier=b.volume.iloc[i]>0 and (b.close.iloc[i]>=current['target'] or b.close.iloc[i]<=current['lower'])
            if barrier or (current['six_close'] and i-int(current['signal_bar'])>=6):pending=('exit',i,None)
        if not held and closed!=days[i] and i in lookup:pending=('entry',i,lookup[i])
    return pos


def atomic_json(path,value):
    import json,os
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2,default=str)+'\n');stream.flush();os.fsync(stream.fileno())


def centre(market,name,contexts,out):
    import hashlib
    from c99x_independent import book
    from c102_independent import series
    frames=[];trades=[];hashes={}
    for ticker,b in market['bary'].items():
        if ticker not in contexts:contexts[ticker]=M.prepare(b)
        made=generate(b,name,context=contexts[ticker]);pos=execute(b,made['events'])
        np.save(out/f'{name}_{ticker}_position.npy',pos)
        hashes[ticker]=hashlib.sha256(pos.astype('<f8').tobytes()).hexdigest()
        for key,frame in made.items():frame.to_parquet(out/f'{name}_{ticker}_{key}.parquet')
        day=book(b,pos,.0005);day['ticker']=ticker;frames.append(day);trades+=series(b,pos,ticker)
    days=pd.concat(frames,ignore_index=True);days.to_parquet(out/f'{name}_days.parquet')
    return days,trades,hashes


def measures(days,trades,market,strategy):
    import c_pokazateli as P
    from c102_independent import extra_metrics
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
    met=P.pokazateli(days,market['stavka'],window,market['bumagi'])
    result={k:float(met[k]) for k in P.KLYUCHI}
    row=P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
    result['years']={str(y):P.srez_goda(row,pd.Timestamp(f'{y}-01-01'),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
    result.update(extra_metrics(days,trades,market,result,strategy,window))
    return result


def compare(out,own,hashes,author_path):
    import json
    other=json.loads(author_path.read_text())['centres'];mx=0.
    for name in own:
        assert hashes[name]==other[name]['position_sha256'],(name,'position arrays differ')
        for key,value in own[name].items():
            pairs=[(value,other[name][key])] if not isinstance(value,dict) else [(v,other[name][key][k]) for k,v in value.items()]
            for a,b in pairs:
                assert np.isclose(a,b,rtol=0,atol=1e-8),(name,key,a,b)
                mx=max(mx,abs(a-b))
    atomic_json(out/'comparison.json',dict(status='PASS',maxdelta=mx,positions=102,
        scope='six main, years, R1/R2, mera/deviations, without_best5/removed count'))
    return mx


def independent_cut(position,times):
    p=np.asarray(position,float);out=np.zeros(len(p));inherited=False
    for i,(time,x) in enumerate(zip(times,p)):
        if pd.Timestamp(time)<pd.Timestamp('2015-01-01'):inherited=x!=0;continue
        if inherited and x==0:inherited=False
        if not inherited:out[i]=x
    return out


def control_versions(full,standard,original,op,strategy,out):
    import c_dvizhok as E
    from c99x_independent import book
    from c102_independent import series
    frames={};primary_hashes={}
    for tag,market in [('original',original),('normalized',standard)]:
        rez=E.poschitat(market,op,s_poziciyami=True)
        for cut in ([False,True] if tag=='original' else [True]):
            name=tag+('_cut' if cut else '_reference');days=[];trades=[];rawdays=[];rawtrades=[]
            for ticker,b in market['bary'].items():
                p=rez['pozicii'].loc[rez['pozicii'].ticker==ticker,'poz'].to_numpy(float)
                if cut:p=independent_cut(p,b.vremya)
                d=book(b,p,.0005);d['ticker']=ticker;days.append(d);trades+=series(b,p,ticker)
                if tag=='normalized':
                    raw=full['bary'][ticker];idx=b.vremya.searchsorted(raw.vremya,side='right')-1
                    q=np.where(idx>=0,p[np.maximum(idx,0)],0.)
                    np.save(out/f'control_{strategy}_{ticker}_position.npy',q)
                    import hashlib
                    primary_hashes[ticker]=hashlib.sha256(q.astype('<f8').tobytes()).hexdigest()
                    d=book(raw,q,.0005);d['ticker']=ticker;rawdays.append(d);rawtrades+=series(raw,q,ticker)
            days=pd.concat(days,ignore_index=True);days.to_parquet(out/f'control_{strategy}_{name}_days.parquet')
            frames[name]=measures(days,trades,market,strategy)
            if rawdays:
                days=pd.concat(rawdays,ignore_index=True);days.to_parquet(out/f'control_{strategy}_primary_days.parquet')
                frames['primary']=measures(days,rawtrades,full,strategy)
    frames['position_sha256']=primary_hashes
    return frames


def compare_controls(own,author_path):
    import json
    other=json.loads(author_path.read_text())['controls'];mx=0.
    links={'primary':None,'original_reference':'original_unmasked_reference',
           'original_cut':'legacy_metrics','normalized_cut':'normalized_standard_metrics'}
    for strategy,versions in own.items():
        assert versions['position_sha256']==other[strategy]['position_sha256']
        for tag,key in links.items():
            theirs=other[strategy] if key is None else other[strategy][key]
            for field,value in versions[tag].items():
                if tag=='original_reference' and field in ('without_best5','removed_best5'):continue
                pairs=[(value,theirs[field])] if not isinstance(value,dict) else [(v,theirs[field][k]) for k,v in value.items()]
                for a,b in pairs:
                    assert np.isclose(a,b,rtol=0,atol=1e-8),(strategy,tag,field,a,b)
                    mx=max(mx,abs(a-b))
    return mx


def main():
    import argparse,sys,hashlib,traceback
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--author',required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'scripts/diap'))
    from c103_inputs import load_markets
    from c102_provenance import digest
    from c103_reproduce import code_dependencies
    files=sorted(code_dependencies({Path(__file__),Path(M.__file__)}))
    atomic_json(out/'source_manifest.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    for p in files:(out/p.name).write_bytes(p.read_bytes())
    market,standard,original,sources=load_markets()
    assert len(market['bary'])==17 and max(b.vremya.max() for b in market['bary'].values())<pd.Timestamp('2021-12-31')
    atomic_json(out/'selected_input_manifest.json',dict(market=digest({k:v for k,v in market.items() if k!='klyuch'}),sources={k:digest(v) for k,v in sources.items()}))
    own={};hashes={};contexts={}
    for name in ['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3']:
        atomic_json(out/f'{name}_START.json',dict(name=name,status='START'))
        try:
            days,trades,hashes[name]=centre(market,name,contexts,out)
            own[name]=measures(days,trades,market,name[:2]);atomic_json(out/f'{name}_metrics.json',own[name])
            print(name,own[name],flush=True)
        except BaseException as error:
            atomic_json(out/f'{name}_ERROR.json',dict(error=str(error),trace=traceback.format_exc()));raise
    atomic_json(out/'independent.json',own)
    from c103_reproduce import controls
    control_result={strategy:control_versions(market,standard,original,op,strategy,out) for strategy,op in controls().items()}
    atomic_json(out/'controls.json',control_result)
    maximum=max(compare(out,own,hashes,Path(args.author)),compare_controls(control_result,Path(args.author)))
    atomic_json(out/'artifact_manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    print('PASS C103 all 102 arrays, primary + years + auxiliary; maxdelta',maximum,flush=True)


if __name__=='__main__':main()

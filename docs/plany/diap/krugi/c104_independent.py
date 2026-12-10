"""Independent C104 structural signals and stateful next-open positions."""
import numpy as np
import pandas as pd
import c104_independent_patterns as F

PARAMETERS={'S5-1':.1,'S5-2':3,'S5-3':2,'S6-1':.25,'S6-2':.5,'S6-3':.1}
MODES={'S5-1':'barrier','S5-2':'pnf','S5-3':'swing','S6-1':'barrier','S6-2':'vwap','S6-3':'divergence'}


def event(b,i,name,p,lower=-np.inf,target=np.inf,eligible=True):
    return dict(signal_bar=i,signal_time=b.vremya.iloc[i]+pd.Timedelta(minutes=10),
        parameter=p,mode=MODES[name],lower=lower,target=target,eligible=bool(eligible),
        cap=pd.NaT if name=='S5-3' else b.den.iloc[i]+pd.Timedelta(hours=18))


def cross_signals(ctx,name,p,stream):
    b=ctx['bars'];rows=[];lookup={}
    for item in stream:lookup.setdefault(item['confirmation_bar'],[]).append(item)
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day];sequence=[];previous=None;seen=False
        for i in g.index:
            if not 600<=b.minute.iloc[i]<1140 or day.weekday()>=5:continue
            for item in lookup.get(i,[]):F.update(sequence,item)
            barrier=d.R1;lower=d.S1;target=np.inf;valid=name=='S5-3'
            if name=='S5-1' and len(sequence)>=5:
                tail=sequence[-5:];values=[x['value'] for x in tail]
                valid=[x['kind'] for x in tail]==['low','high','low','high','low'] and values[0]<values[2]<values[4]
                valid=valid and abs(values[1]-d.R1)<=p*d.atr20 and abs(values[3]-d.R1)<=p*d.atr20
                if valid:barrier=max(d.R1,values[1],values[3]);lower=values[4];target=d.R2
            if F.ready(d) and valid and previous is not None and b.volume.iloc[i]>0 and not seen:
                if b.close.iloc[previous]<=barrier<b.close.iloc[i]:
                    accepted=True if name=='S5-3' else lower<b.close.iloc[i]<target
                    rows.append(event(b,i,name,p,lower,target,accepted));seen=True
            previous=i
    return rows


def structure_signals(ctx,name,p,stream):
    b=ctx['bars'];w=ctx['vwap'];lookup={};events=[]
    for item in stream:lookup.setdefault(item['confirmation_bar'],[]).append(item)
    for day,g in b.groupby('den'):
        d=ctx['days'].loc[day];sequence=[];fixed=None;k=None;done=False
        for i in g.index:
            for item in lookup.get(i,[]):F.update(sequence,item)
            if day.weekday()>=5 or not F.ready(d) or done:continue
            if fixed is None:
                length=2 if name=='S6-1' else 3;tail=sequence[-length:]
                kinds=[x['kind'] for x in tail]
                if name=='S6-1':qualifies=kinds==['high','low'] and tail[0]['value']-tail[1]['value']>=p*d.atr20
                else:qualifies=kinds==['low','high','low'] and tail[2]['value']<tail[0]['value'] and w[tail[2]['center_bar']]-w[tail[0]['center_bar']]>=p*d.atr20
                if qualifies:fixed=[dict(x) for x in tail];k=i
            if fixed is None or i<=k:continue
            if name=='S6-1':
                h,l=[x['center_bar'] for x in fixed]
                def cost(first,last):
                    part=b.iloc[first:last+1];v=part.volume.clip(lower=0);return np.dot(v,part.typical)/v.sum()
                before=max(cost(h,i-1),cost(l,i-1));now=max(cost(h,i),cost(l,i))
                if b.volume.iloc[i]>0 and b.close.iloc[i-1]<=before and b.close.iloc[i]>now:
                    low,high=fixed[1]['value'],fixed[0]['value'];events.append(event(b,i,name,p,low,high,low<b.close.iloc[i]<high));done=True
            else:
                low,high=fixed[2]['value'],fixed[1]['value']
                if b.volume.iloc[i]>0:
                    if b.close.iloc[i]<=low:done=True
                    elif b.close.iloc[i-1]<=high<b.close.iloc[i]:events.append(event(b,i,name,p,low,eligible=b.close.iloc[i]>w[i]));done=True
                if i-k>=6:done=True
    return events


def generate(raw,name,parameter=None,context=None):
    ctx=F.prepare(raw) if context is None else context;b=ctx['bars'];p=PARAMETERS[name] if parameter is None else parameter
    stream=F.extrema(b,int(p) if name=='S5-3' else 1,standard=name=='S5-1');journal=[]
    groups=[(day,list(g.index)) for day,g in b.groupby('den')]
    if name in ('S5-1','S5-3'):events=cross_signals(ctx,name,p,stream)
    elif name=='S5-2':
        found,journal=F.pnf(b,groups,ctx['days'],p);events=[event(b,i,name,p,low) for i,low in found]
    elif name in ('S6-1','S6-3'):events=structure_signals(ctx,name,p,stream)
    else:
        events=[]
        for day,indices in groups:
            d=ctx['days'].loc[day]
            if day.weekday()>=5 or not F.ready(d):continue
            blocks=F.blocks(b,indices,.1*d.vol20)
            for n in range(2,len(blocks)):
                left,middle,right=blocks[n-2:n+1]
                if left['I']<=-p and abs(middle['I'])<p and right['I']>=p:
                    i=right['bar'];events.append(event(b,i,name,p,eligible=b.close.iloc[i]>ctx['vwap'][i]));break
    return dict(events=pd.DataFrame(events),extrema=pd.DataFrame(stream),pnf=pd.DataFrame(journal))


def calendar_cap(time):
    day=pd.Timestamp(time).normalize();count=0
    while count<6:
        day+=pd.Timedelta(days=1)
        if day.weekday()<5:count+=1
    return day+pd.Timedelta(hours=10)


def execute(raw,generated,context=None,trace=False):
    ctx=F.prepare(raw) if context is None else context
    b=ctx['bars'];p=np.zeros(len(b));rows=generated['events'];lookup={} if rows.empty else {int(x['signal_bar']):x for x in rows.to_dict('records')}
    rev=generated.get('pnf',pd.DataFrame());rev=set() if rev.empty else set(rev.loc[rev.reversal_down,'bar'])
    lows={};ext=generated.get('extrema',pd.DataFrame())
    if not ext.empty:
        for x in ext.to_dict('records'):
            if x['kind']=='low':lows.setdefault(x['confirmation_bar'],[]).append(x)
    w=ctx['vwap'];ban=b.zapret_div.to_numpy(bool) if 'zapret_div' in b else np.zeros(len(b),bool)
    held=False;pending=None;state=None;closed=None;seen=set();decisions=[];states=[]
    for i in range(len(b)):
        day=b.den.iloc[i];time=b.vremya.iloc[i]
        if held and time>=state['cap']:held=False;pending=None;closed=day
        elif pending:
            kind,signal,e=pending
            if kind=='exit' and held:held=False;closed=day
            elif kind=='entry' and not held and day!=closed:
                valid=e['eligible'] and day>=pd.Timestamp('2015-01-01') and day.weekday()<5 and day==b.den.iloc[signal] and 660<=b.minute.iloc[signal]<=1070 and not ban[i]
                valid=valid and b.volume.iloc[signal]>0 and time>=b.vremya.iloc[signal]+pd.Timedelta(minutes=10)
                valid=valid and (e['mode']=='swing' or time<e['cap'])
                if valid:
                    held=True;state=dict(e,Z=e['lower'],entry=i)
                    if e['mode']=='swing':state['cap']=calendar_cap(time)
        pending=None;p[i]=float(held)
        if held:states.append(dict(bar=i,cap=state['cap'],mode=state['mode'],entry=state['entry'],lower=state['lower'],target=state['target'],old_Z=state['Z']))
        if held and b.volume.iloc[i]>0:
            C=b.close.iloc[i];mode=state['mode'];hit=False
            if mode=='swing':
                hit=C<=state['Z']
                if not hit:
                    values=[x['value'] for x in lows.get(i,[]) if x['center_bar']>=state['entry']]
                    if values:state['Z']=max(state['Z'],max(values))
            else:hit=C<=state['lower'] or (mode=='barrier' and C>=state['target']) or (mode=='pnf' and i in rev) or (mode in ('vwap','divergence') and C<w[i])
            if hit:pending=('exit',i,None)
        if i in lookup and day not in seen and b.volume.iloc[i]>0:
            seen.add(day);scheduled=not held and day!=closed and day>=pd.Timestamp('2015-01-01')
            decisions.append(dict(signal_bar=i,occupied=held,eligible=lookup[i]['eligible'],scheduled=scheduled))
            if scheduled:pending=('entry',i,lookup[i])
    return dict(position=p,decisions=pd.DataFrame(decisions),states=pd.DataFrame(states)) if trace else p


def independent_centre(market,name,out,contexts):
    import c104_independent_book as B
    out.mkdir(exist_ok=False);positions={}
    for ticker,b in market['bary'].items():
        if ticker not in contexts:contexts[ticker]=F.prepare(b)
        made=generate(b,name,context=contexts[ticker]);run=execute(b,made,context=contexts[ticker],trace=True)
        positions[ticker]=run['position']
        for key,frame in made.items():frame.to_parquet(out/f'{ticker}_{key}.parquet',index=False)
        for key in ['decisions','states']:run[key].to_parquet(out/f'{ticker}_{key}.parquet',index=False)
    return dict(views={'primary':B.money_view(market,positions,out/'primary',name[:2])})


def callback_record(out,name,strategy,run_id,provenance_sha):
    import uuid
    from pathlib import Path
    from c104_registry import append_start
    import c104_independent_book as B
    entry=dict(attempt_id=uuid.uuid4().hex,run_id=run_id,provenance_sha256=provenance_sha)
    B.write(out/'outcomes.jsonl',dict(name=name,strategy=strategy,status='START',**entry),append=True)
    root=Path(__file__).resolve().parents[4]
    append_start(root/f'docs/plany/diap/cel/prosmotry_c104_independent_{strategy}.csv','independent_'+name,'fixed reproduction; no new idea',entry)
    return entry


def calculate(out,authorization,author_run=None):
    from pathlib import Path
    import uuid
    from c103_inputs import load_markets
    from c104_provenance import provenance,source_closure,target_snapshot
    from c104_reproduce import operations
    import c104_independent_book as B
    root=Path(__file__).resolve().parents[4];B.write(out/'RUN_START.json',dict(scope='independent fixed six centres andtwo controls/fourviews; no new hypothesis',authorization=authorization))
    target=target_snapshot(root/'docs/plany/diap/celi_chestnyj.csv')
    goals={'S5':(1.28,1.8,-1.9,57.8),'S6':(2.06,3.7,-4.7,61.4)}
    for s,values in goals.items():
        for key,value in zip(['sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct'],values):assert target['values'][s][key]==value
    full,standard,original,sources=load_markets();assert len(full['bary'])==17 and max(b.vremya.max() for b in full['bary'].values())<pd.Timestamp('2021-12-31')
    ops=operations();seeds=[Path(__file__),Path(B.__file__),Path(F.__file__)]
    provenance_value=provenance(full,standard,original,sources,ops,seeds=seeds)
    B.write(out/'provenance.json',provenance_value);proof_sha=B.sha(out/'provenance.json');snap=out/'sources';snap.mkdir()
    for n,path in enumerate(source_closure(seeds)):(snap/f'{n}_{path.name}').write_bytes(path.read_bytes())
    run_id=uuid.uuid4().hex;callbacks={};contexts={}
    for name in ['control_S5','control_S6']+list(PARAMETERS):
        strategy=name[-2:] if name.startswith('control') else name[:2]
        entry=callback_record(out,name,strategy,run_id,proof_sha)
        try:
            if name.startswith('control'):value=B.controls(full,standard,original,ops[strategy],strategy,out/name)
            else:value=independent_centre(full,name,out/name,contexts)
            callbacks[name]=value;B.write(out/'outcomes.jsonl',dict(name=name,status='SUCCESS',**entry),append=True)
            print('OWN',name,{v:round(x['metrics']['sharpe_ew'],8) for v,x in value['views'].items()},flush=True)
        except BaseException as error:
            B.write(out/'outcomes.jsonl',dict(name=name,status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'ERROR',message=str(error),**entry),append=True);raise
    assert provenance(full,standard,original,sources,ops,seeds=seeds)==provenance_value,'source/selected inputs/targets changed during own RUN'
    B.write(out/'result.json',dict(status='OWN_COMPLETE',callbacks=callbacks))
    if author_run is not None and (author_run/'selected/result.json').exists():B.compare_saved(out,author_run,out/'comparison.json')
    else:B.write(out/'comparison_pending.json',dict(status='DEFERRED',reason='own complete; author result not yet compared'))
    files=[p for p in out.rglob('*') if p.is_file()]
    import os
    for p in files:
        with p.open('rb') as stream:os.fsync(stream.fileno())
    B.write(out/'artifact_manifest.json',{str(p.relative_to(out)):B.sha(p) for p in files})


def main():
    import argparse,sys
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--author-run',type=Path)
    parser.add_argument('--check',action='store_true');parser.add_argument('--parent-go');parser.add_argument('--synthetic-proof',type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'scripts/diap'))
    import c104_independent_book as B
    if args.check:
        B.verify_own(args.out)
        if args.author_run is not None:print(B.compare_saved(args.out,args.author_run),flush=True)
        print('PASS read-only own sealed inventory/positions; no market/strategy calls',flush=True);return
    if args.out.exists():raise FileExistsError(args.out)
    from c104_reproduce import proof_guard
    authorization=proof_guard(args.parent_go,args.synthetic_proof);args.out.mkdir(parents=True,exist_ok=False)
    try:calculate(args.out,authorization,args.author_run)
    except BaseException as error:B.write(args.out/'RUN_ERROR.json',dict(error=str(error)));raise


if __name__=='__main__':main()

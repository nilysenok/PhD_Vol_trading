"""One independent C128 saved-only support pass; no market/strategy imports."""
import argparse,hashlib,io,json,math,os,tempfile
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
ROOT=Path(__file__).resolve().parents[4]
ARCHIVE=ROOT/'data/run/diap_c128_independent_01/selected'
CARD=BASE/'kartochki/C129_SUPPORT.md'
NAMES={'C128:REF118-S5':('trades','dni'),'C128:ALL-S6':('events','decisions','ledger')}
CLASSES=('A_PLUS','A_MINUS','B_YES','B_NO','B_EDGE','C_YES','C_NO')
START=pd.Timestamp('2015-01-01');END=pd.Timestamp('2021-12-31')


def require(value,message):
    if not value:raise ValueError(message)


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha(data):return hashlib.sha256(data).hexdigest()


def timestamp(value,missing=False):
    result=pd.Timestamp(value)
    require((missing and pd.isna(result)) or (not pd.isna(result) and result.tzinfo is None),'Non-naive/missing timestamp')
    return result


def inside(value):return START<=value<END


def read_bound(root,relative,expected=None):
    path=Path(relative);require(not path.is_absolute() and '..' not in path.parts,'Noncanonical artifact path')
    path=root/path;require(path.resolve(strict=True)==path and path.is_file(),'Escaping/symlink artifact')
    payload=path.read_bytes();actual=sha(payload)
    if expected is not None:require(actual==expected,'SHA mismatch '+str(relative))
    return payload,actual


def lifecycle(payload):
    rows=[json.loads(line) for line in payload.decode().splitlines()];active={};done={};run=None;provenance=None
    for r in rows:
        require(isinstance(r,dict),'Lifecycle schema');run=run or r['run_id'];provenance=provenance or r['provenance_sha256']
        require(r['run_id']==run and r['provenance_sha256']==provenance,'Lifecycle binding')
        if r['status']=='START':
            k=r['attempt_id'];require(k not in active and k not in done,'Duplicate START');active[k]=r
        elif r['status'] in ('SUCCESS','ERROR','INTERRUPTED'):
            k=r['attempt_id'];require(k in active and k not in done,'Unmatched terminal')
            require(r['name']==active[k]['name'] and r['strategy']==active[k]['strategy'],'Attempt crossbinding');done[k]=r;del active[k]
    require(not active,'Unfinished attempts');chosen={}
    for name in NAMES:
        records=[r for r in done.values() if r['name']==name];require(len(records)==1 and records[0]['status']=='SUCCESS','Expected one selected SUCCESS')
        chosen[name]=records[0]
    return chosen,dict(run_id=run,provenance_sha256=provenance,attempts=len(done),statuses={s:sum(r['status']==s for r in done.values()) for s in ('SUCCESS','ERROR','INTERRUPTED')})


def load(root):
    journal,digest=read_bound(root,'lifecycle.jsonl');chosen,info=lifecycle(journal);bindings={'lifecycle.jsonl':digest};tables={}
    for name,needed in NAMES.items():
        event=chosen[name];payload,h=read_bound(root,event['manifest'],event['manifest_sha256']);bindings[event['manifest']]=h;m=json.loads(payload)
        require(m['attempt_id']==event['attempt_id'] and m['name']==name and m['run_id']==event['run_id'] and m['provenance_sha256']==event['provenance_sha256'],'Manifest crossbinding')
        view=m['views']['primary'];require(view['metadata']['policy_id']==name and type(view['metadata']['offset']) is int and view['metadata']['offset']==0 and view['metadata']['policy_years']==list(range(2015,2022)),'Primary policy binding');tables[name]={}
        for key in needed:
            record=view['artifacts'][key];data,h=read_bound(root,record['path'],record['sha256']);bindings[record['path']]=h;frame=pd.read_parquet(io.BytesIO(data))
            require(len(frame)==record['rows'] and list(frame)==record['columns'] and [str(d) for d in frame.dtypes]==record['dtypes'],'Table schema '+key)
            tables[name][key]=frame
    return tables,dict(inputs=bindings,lifecycle=info)


def ref_groups(tables,groups):
    trades=tables['trades'];days=tables['dni'];net={}
    for r in days.itertuples():
        day=timestamp(r.den);require(day==day.normalize(),'Non-midnight day');key=(str(r.ticker),day)
        require(key not in net and math.isfinite(float(r.net)),'Duplicate/nonfinite daily net');net[key]=float(r.net)
    purchases={}
    for r in trades.itertuples():
        entry=timestamp(r.vhod);exit=timestamp(r.vyhod,missing=True)
        require(pd.isna(exit) or exit>=entry,'Exit before entry')
        if not inside(entry) or (not pd.isna(exit) and exit.normalize()==entry.normalize()):continue
        key=(str(r.ticker),entry.normalize());require(key not in purchases and key in net,'Duplicate/missing purchase day');purchases[key]=net[key]
        groups['A_PLUS' if net[key]>0 else 'A_MINUS'].append(key)
    byday={}
    for (ticker,day),value in purchases.items():byday.setdefault(day,[]).append((ticker,value))
    for day,rows in byday.items():
        if len(rows)<2:continue
        total=math.fsum(value for t,value in rows);yes=sum(value>0 for t,value in rows)*2>len(rows) and total>0
        for t,value in rows:
            if value<=0:groups['B_YES' if yes else 'B_NO'].append((t,day))
            if value<=0 and abs(total)<=2e-12:groups['B_EDGE'].append((t,day))
    return dict(eligible_purchases=len(purchases),open_eligible=sum(pd.isna(r.vyhod) and inside(timestamp(r.vhod)) for r in trades.itertuples()))


def event_links(tables):
    events=tables['events'];decisions=tables['decisions'];ledger=tables['ledger'];byid={};dmap={};entries={};exits={};evening=set()
    require(decisions.selected.dtype.kind=='b','Selected must be bool')
    for e in events.itertuples():
        key=str(e.source_id);at=timestamp(e.signal_time);day=timestamp(e.signal_date)
        require(key not in byid and key and day==at.normalize() and e.strategy=='S6' and bool(e.admission_ready),'Event source schema');byid[key]=e
        require(e.reason in ('day','ready'),'Unknown ALL-S6 event')
        if e.reason=='ready':
            require(at==day+pd.Timedelta(minutes=1070),'Evening time not17:50');pair=(str(e.ticker),day);require(pair not in evening,'Duplicate evening');evening.add(pair)
    for d in decisions.itertuples():
        key=str(d.source_id);require(key not in dmap and key in byid,'Decision source inventory');e=byid[key]
        require((d.ticker,d.bar,timestamp(d.decision_time),d.action)==(e.ticker,e.bar,timestamp(e.signal_time),'source'),'Decision crossbinding')
        require(bool(d.selected)==(d.reason=='selected') and d.reason in ('selected','warmup','occupied_or_closed_day'),'Decision reason');dmap[key]=d
    require(set(byid)==set(dmap),'Missing decisions')
    for r in ledger.itertuples():
        key=str(r.source_id);require(key in byid and dmap[key].selected and r.ticker==byid[key].ticker,'Ledger source binding')
        at=timestamp(r.timestamp);require(at>=timestamp(byid[key].signal_time),'Fill before signal')
        if float(r.x)==1.:
            require(r.reason=='entry' and float(r.old_x)==0. and key not in entries,'Entry schema');entries[key]=r
        else:
            require(float(r.x)==0. and float(r.old_x)==1. and r.reason in ('cap','vwap') and key not in exits,'Exit schema');exits[key]=r
    require(set(exits)<=set(entries),'Orphan exits')
    for key,r in exits.items():require(timestamp(r.timestamp)>=timestamp(entries[key].timestamp),'Exit before fill')
    return byid,entries,exits,evening


def day_groups(tables,groups):
    events,entries,exits,evening=event_links(tables);seen=set();count=0
    for key,r in entries.items():
        e=events[key];entry=timestamp(r.timestamp);day=entry.normalize()
        if e.reason!='day' or not inside(entry):continue
        require(day==timestamp(e.signal_date) and entry<day+pd.Timedelta(minutes=1070),'Day fill outside window')
        pair=(str(r.ticker),day);require(pair not in seen,'Duplicate day purchase');seen.add(pair)
        if key in exits and timestamp(exits[key].timestamp)<day+pd.Timedelta(hours=18):continue
        groups['C_YES' if pair in evening else 'C_NO'].append(pair);count+=1
    return dict(day_entries=len(seen),eligible_day_entries=count)


def analyze(tables):
    groups={key:[] for key in CLASSES};details=ref_groups(tables['C128:REF118-S5'],groups);details.update(day_groups(tables['C128:ALL-S6'],groups))
    output={};coverage={}
    for key,rows in groups.items():
        require(len(rows)==len(set(rows)),'Duplicate group');output[key]=[[t,d.strftime('%Y-%m-%d')] for t,d in sorted(rows,key=lambda x:(x[0],x[1]))];coverage[key]={}
        for half in ('R1','R2'):
            subset=[(t,d) for t,d in rows if (d.year<=2018)==(half=='R1')];dates=len({d for t,d in subset});tickers=len({t for t,d in subset})
            coverage[key][half]=dict(pairs=len(subset),dates=dates,tickers=tickers,pass_necessary=dates>=20 and tickers>=5)
    verdict={name:all(coverage[c][h]['pass_necessary'] for c in needed for h in ('R1','R2')) for name,needed in dict(A=('A_PLUS','A_MINUS'),B=('B_YES','B_NO'),C=('C_YES','C_NO')).items()}
    return dict(groups=output,coverage=coverage,necessary_support=verdict,details=details,open_semantics='NaT counted as held E at own date close; no future execution asserted')


def syncdir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def durable(path,value):
    with Path(path).open('xb') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    syncdir(Path(path).parent)


def append(path,value):
    with Path(path).open('ab') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    syncdir(Path(path).parent)


def run(out):
    out=Path(out);require(out.parent.resolve()==(BASE/'state').resolve() and out.name.startswith('support129_check'),'Output allowlist');out.mkdir(exist_ok=False);syncdir(out.parent)
    code=sha(Path(__file__).read_bytes());card=sha(CARD.read_bytes());proof=BASE/'state/support129_check_synthetic.json'
    synthetic=json.loads(proof.read_bytes());require(synthetic['status']=='PASS' and synthetic['source_sha256']==code,'Synthetic proof missing/stale')
    start=dict(status='START',utc=datetime.now(timezone.utc).isoformat(),role='independent',archive=str(ARCHIVE),source_sha256=code,card_sha256=card,synthetic_sha256=sha(proof.read_bytes()))
    append(out/'journal.jsonl',start)
    try:
        root=ARCHIVE.resolve(strict=True);require(root.is_dir(),'Archive root');tables,binding=load(root);value=analyze(tables)
        value.update(status='SUCCESS',role='independent',archive=str(root),source_sha256=code,card_sha256=card,**binding)
        durable(out/'result.json',value);append(out/'journal.jsonl',dict(status='SUCCESS',result_sha256=sha((out/'result.json').read_bytes()),utc=datetime.now(timezone.utc).isoformat()))
        return value
    except BaseException as e:append(out/'journal.jsonl',dict(status='ERROR',type=type(e).__name__,message=str(e),utc=datetime.now(timezone.utc).isoformat()));raise


def synthetic_tables():
    day=pd.Timestamp('2015-01-05');later=pd.Timestamp('2019-01-07');trades=[];daily=[]
    for d,values in ((day,{'A':1.,'B':-.4,'C':1.}),(day+pd.Timedelta(days=1),{'A':1.,'B':-1.}),(later,{'A':0.,'B':0.})):
        for t,net in values.items():
            trades.append(dict(ticker=t,vhod=d+pd.Timedelta(hours=18),vyhod=d+pd.Timedelta(days=1,hours=10)))
            daily.append(dict(ticker=t,den=d,net=net))
    edge=pd.Timestamp('2021-12-30');trades.append(dict(ticker='Z',vhod=edge+pd.Timedelta(hours=18),vyhod=pd.NaT));daily.append(dict(ticker='Z',den=edge,net=-.1))
    trades.append(dict(ticker='X',vhod=day+pd.Timedelta(hours=12),vyhod=day+pd.Timedelta(hours=18)));daily.append(dict(ticker='X',den=day,net=100.))
    events=[];decisions=[];ledger=[]
    for i,(t,exitminute,evening) in enumerate((('A',1079,False),('B',1080,True),('C',None,False),('D',2040,False),('E',None,False))):
        key='day_'+t;events.append(dict(source_id=key,ticker=t,strategy='S6',bar=i*10,signal_time=day+pd.Timedelta(hours=12),signal_date=day,admission_ready=True,reason='day'))
        decisions.append(dict(source_id=key,ticker=t,bar=i*10,decision_time=day+pd.Timedelta(hours=12),action='source',selected=True,reason='selected'))
        if t!='E':ledger.append(dict(source_id=key,ticker=t,bar=i*10+1,timestamp=day+pd.Timedelta(hours=12),x=1.,old_x=0.,reason='entry'))
        if exitminute is not None:ledger.append(dict(source_id=key,ticker=t,bar=i*10+2,timestamp=day+pd.Timedelta(minutes=exitminute),x=0.,old_x=1.,reason='cap' if exitminute>=1080 else 'vwap'))
        if evening:
            events.append(dict(source_id='eve_'+t,ticker=t,strategy='S6',bar=i*10+3,signal_time=day+pd.Timedelta(minutes=1070),signal_date=day,admission_ready=True,reason='ready'))
            decisions.append(dict(source_id='eve_'+t,ticker=t,bar=i*10+3,decision_time=day+pd.Timedelta(minutes=1070),action='source',selected=False,reason='occupied_or_closed_day'))
    return {'C128:REF118-S5':dict(trades=pd.DataFrame(trades),dni=pd.DataFrame(daily)),
        'C128:ALL-S6':dict(events=pd.DataFrame(events),decisions=pd.DataFrame(decisions).astype({'selected':bool}),ledger=pd.DataFrame(ledger))}


def synthetic_archive(root,tables):
    events=[];common=dict(run_id='generated',provenance_sha256='0'*64)
    for i,(name,selected) in enumerate(tables.items()):
        folder=root/str(i);folder.mkdir();artifacts={}
        for key,f in selected.items():
            path=folder/(key+'.parquet');f.to_parquet(path,index=False);artifacts[key]=dict(path=str(path.relative_to(root)),sha256=sha(path.read_bytes()),rows=len(f),columns=list(f),dtypes=[str(x) for x in f.dtypes])
        m=dict(common,name=name,strategy=name[-2:],attempt_id=str(i),views={'primary':dict(metadata=dict(policy_id=name,offset=0,policy_years=list(range(2015,2022))),artifacts=artifacts)})
        durable(folder/'manifest.json',m)
        events.extend([dict(common,status='START',attempt_id=str(i),name=name,strategy=name[-2:]),dict(common,status='SUCCESS',attempt_id=str(i),name=name,strategy=name[-2:],manifest=str((folder/'manifest.json').relative_to(root)),manifest_sha256=sha((folder/'manifest.json').read_bytes()))])
    (root/'lifecycle.jsonl').write_text(''.join(canonical(r)+'\n' for r in events));return events


def selftest():
    tests=[];source=synthetic_tables();value=analyze(source);g=value['groups'];d='2015-01-05';d2='2015-01-06';late='2019-01-07'
    require(g['A_PLUS']==[['A',d],['A',d2],['C',d]],'Synthetic positive selection');tests.append('positive/overnight/intraday')
    require(['Z','2021-12-30'] in g['A_MINUS'] and value['details']['open_eligible']==1,'Open edge semantics');tests.append('open edge included')
    require(g['B_YES']==[['B',d]] and g['B_NO']==[['A',late],['B',d2],['B',late]],'Strict majority/sum/zero');tests.append('B majority/sum/zero')
    require(g['B_EDGE']==[['A',late],['B',d2],['B',late]],'Nonpositive B edge');tests.append('B_EDGE nonpositive')
    require(g['C_YES']==[['B',d]] and g['C_NO']==[['C',d],['D',d]],'18:00 inclusive/open/late/unfilled');tests.append('C ledger classes')
    require(not any(value['necessary_support'].values()),'Synthetic undercoverage');tests.append('coverage both halves')
    import copy
    for case in ('duplicate_trade','missing_day','duplicate_decision','wrong_time','orphan_exit','unselected_entry'):
        changed=copy.deepcopy(source);ref=changed['C128:REF118-S5'];day=changed['C128:ALL-S6']
        if case=='duplicate_trade':ref['trades']=pd.concat([ref['trades'],ref['trades'].iloc[:1]],ignore_index=True)
        elif case=='missing_day':ref['dni']=ref['dni'].iloc[1:]
        elif case=='duplicate_decision':day['decisions']=pd.concat([day['decisions'],day['decisions'].iloc[:1]],ignore_index=True)
        elif case=='wrong_time':day['events'].loc[day['events'].reason=='ready','signal_time']+=pd.Timedelta(minutes=1)
        elif case=='orphan_exit':day['ledger'].loc[0,'source_id']='missing'
        else:day['decisions'].loc[0,['selected','reason']]=[False,'occupied_or_closed_day']
        try:analyze(changed)
        except ValueError:tests.append(case)
        else:raise AssertionError('Accepted '+case)
    with tempfile.TemporaryDirectory(prefix='support129_synthetic_') as folder:
        root=Path(folder).resolve();events=synthetic_archive(root,source);loaded,binding=load(root)
        require(analyze(loaded)==value and len(binding['inputs'])==8,'Saved exact roundtrip');tests.append('lifecycle/manifests/five tables')
        payload=(root/'0/trades.parquet').read_bytes();(root/'0/trades.parquet').write_bytes(payload+b'bad')
        try:load(root)
        except ValueError:tests.append('corrupt SHA')
        else:raise AssertionError('Accepted corruption')
        (root/'0/trades.parquet').write_bytes(payload)
        for rows in ([events[0],*events],[dict(events[0],attempt_id='bad'),*events[1:]],events[:-1]):
            try:lifecycle(('\n'.join(canonical(r) for r in rows)).encode())
            except ValueError:tests.append('lifecycle rejection')
            else:raise AssertionError('Accepted bad lifecycle')
        path=root/'existing';durable(path,dict(value=1))
        try:durable(path,dict(value=2))
        except FileExistsError:tests.append('no overwrite')
        else:raise AssertionError('Overwritten')
        for path in ('../escape','/absolute'):
            try:read_bound(root,path)
            except ValueError:tests.append('path guard')
            else:raise AssertionError('Accepted path')
    return dict(status='PASS',checks=len(tests),tests=tests,history_reads=0,source_sha256=sha(Path(__file__).read_bytes()),card_sha256=sha(CARD.read_bytes()))


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--selftest',action='store_true');mode.add_argument('--run',action='store_true');a=p.parse_args()
    if a.selftest:
        result=selftest();durable(BASE/'state/support129_check_synthetic.json',result)
    else:result=run(BASE/'state/support129_check_01')
    print(canonical(result))


if __name__=='__main__':main()

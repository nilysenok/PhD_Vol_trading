"""Generated independent ledgers and exact C125 checks. Nothing from a real run."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import log

import pandas as pd

from analiz124_check_fixture import fake, DAYS, START, END, OPEN, BUY
from analiz124_effects_check import pair, require
from analiz125_check_effects import criteria, partitions, support


def sample(key,cash):
    tables,metric = fake('REF118-S5')
    if cash:
        tables['positions']['position'] = 0.
        tables['dni'][['net','komissiya','eksp','vhody','oborot']] = 0.
        for k in ('trades','best5_selected'):
            tables[k] = tables[k].iloc[:0].copy()
    if key.startswith('CTRL'):
        return tables,metric
    dates = [] if cash and not key.startswith('REF118') else [DAYS[0]] if cash else [DAYS[0],START]
    times = [d+pd.Timedelta(minutes=1070) for d in dates]
    events = [(str(i),'T0',d,at) for i,(d,at) in enumerate(zip(dates,times))]
    evening = [('T'+str(i),d,'accepted' if i==0 and d in dates else 'none',i==0 and d in dates)
               for i in range(17) for d in DAYS]
    decisions = [(src,at,at.year>=2015,'warmup' if at.year<2015 else 'selected')
                 for src,t,d,at in events]
    tables.update(
        events=pd.DataFrame(events,columns='source_id ticker signal_date signal_time'.split()),
        evening=pd.DataFrame(evening,columns='ticker day reason admitted'.split()),
        decisions=pd.DataFrame(decisions,columns='source_id decision_time selected reason'.split()),
        orders=pd.DataFrame([] if cash else [('1','filled')],columns=['source_id','status']),
        ledger=pd.DataFrame([] if cash else [('1','T0',BUY,'entry'),('1','T0',OPEN,'cap')],
                            columns='source_id ticker timestamp reason'.split()))
    return tables,metric


def archive(root,cash):
    root.mkdir()
    ids = [f'{p}-S{s}' for p in ('CTRL','REF118','RECLAIM','GAPUP','OPENFLOW') for s in (5,6)]
    ids.extend(f'S{s}-{i}' for s in (5,6) for i in (1,2,3))
    common = dict(run_id='generated',provenance_sha256='fake')
    (root/'provenance.json').write_text(json.dumps(dict(**common,provenance=dict(role='independent',round='C125'))))
    rows = [dict(**common,status='RUN_START'), dict(**common,status='SOURCE_SNAPSHOTS')]
    for key in ids:
        base = dict(**common,attempt_id=key,name='C125:'+key)
        rows.append(dict(**base,status='START'))
        tables,m = sample(key,cash)
        artifacts = {}
        for field, frame in tables.items():
            dest = root/f'{key}_{field}.parquet'
            frame.to_parquet(dest,index=False)
            artifacts[field] = dict(path=dest.name,rows=len(frame),sha256=sha256(dest.read_bytes()).hexdigest())
        label = 'normalized_cut_fullraw' if key.startswith('CTRL') else 'primary'
        manifest = root/(key+'.json')
        manifest.write_text(json.dumps(dict(**base, views={label:dict(artifacts=artifacts,metrics=m)})))
        rows.append(dict(**base,status='SUCCESS',manifest=manifest.name,
                         manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
    rows.append(dict(**common,status='RUN_SUCCESS'))
    (root/'lifecycle.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


def cohort_checks():
    def trial(names,signals):
        trades = pd.DataFrame([dict(ticker=k,vhod=START,rezultat=float(i+1),rest=0.)
                               for i,k in enumerate(names)])
        return dict(trades=trades,signals={(k,START) for k in signals})
    a = trial('ABC','ABCD')
    r = trial('A','AC')
    b = trial('ADE','ABCDE')
    x,sets = partitions(a,r,b,pair(a['trades'],b['trades']),pair(a['trades'],r['trades']))
    for k,t,net in [('raw_new','B',2.),('blocked_ref','C',3.),('direct','E',3.),('indirect','D',2.)]:
        require(x[k]==1 and x[k+'_net']==net and sets[k]==[(t,str(START.date()))],k)
    require(x['n1']==[1,3,0,0] and x['n3']==x['n2']==[1,2,0,0] and x['n4']==[1,1,0,0],'membership')
    keys = {(str(i%5),d+pd.Timedelta(days=i)) for d in (pd.Timestamp('2018-01-01'),END) for i in range(20)}
    ok = support(keys)
    require(ok == [20,5,20,5],'threshold')
    effect = dict(n1=ok,n2=ok,n3=ok,n4=[0,0,0,0])
    ours,other = dict(X=1.,K=1.,tr=1),dict(X=0.,K=0.,tr=1)
    for num in (1,2,3):
        gates,passed,status = criteria(num,ours,other,effect,-1.,-2.)
        require(passed and status=='PASS' and ('DD' in gates)==(num==3),'diagnostic n4 or DD')
    require(criteria(3,ours,other,effect,-1.,-1.)[-1]=='FAIL','strict drawdown')
    require(criteria(2,dict(ours,X=2e-12),other,effect,-1.,-2.)[-1]=='FAIL','strict money')
    for key in ('n1','n2','n3'):
        require(criteria(2,ours,other,dict(effect,**{key:[20,5,19,5]}),-1.,-2.)[-1]=='INCONCLUSIVE',key)


def history(prefix,status):
    rows = list(map(json.loads,prefix.with_suffix('.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows]==['START',status],'lifecycle')
    for row in rows:
        require(datetime.fromisoformat(row['stamp']).tzinfo==timezone.utc,'UTC')
    if status=='SUCCESS':
        require(len(rows[1]['hashes'])==3 and rows[1]['books']==16,'outputs')
        for filename,digest in rows[1]['hashes'].items():
            require(sha256((prefix.parent/filename).read_bytes()).hexdigest()==digest,'output digest')
    return rows[-1]


def exercise(temp,recorded):
    cohort_checks()
    for cash in (False,True):
        root = temp/('empty' if cash else 'active')
        archive(root,cash)
        prefix = root/'analiz125_check'
        recorded(prefix,root)
        history(prefix,'SUCCESS')
        report = json.loads(prefix.with_suffix('.json').read_text())
        extra = json.loads((root/'analiz125_check_details.json').read_text())
        require(len(report['books'])==16 and len(report['effects'])==6,'inventory')
        book = report['books']['S5-2']
        require(abs(book['X']-(0. if cash else log(1.02)-.001-.65/365)) < 1e-14 and book['K']==0., 'X and K')
        counts = extra['details']['REF118-S5']['reasons']
        require(len(counts)==7 and '2014' not in counts and sum(counts['2018']['evening'].values())==17,
                'warmup or evening')
        require(counts['2019']['ledger']==({} if cash else {'cap':1}), 'execution year')
        require(counts['2018']['orders']==({} if cash else {'filled':1}),'order year')
        require(extra['comparisons']['S5-1']['status']=='INCONCLUSIVE','support')
        try:
            recorded(prefix,root)
        except FileExistsError:
            history(prefix,'SUCCESS')
        else:
            raise AssertionError('overwritten')
    (root/'REF118-S5_positions.parquet').write_bytes(b'mutation')
    failure = temp/'bad'
    try:
        recorded(failure,root)
    except ValueError as exc:
        require('SHA' in str(exc),'wrong mutation failure')
    else:
        raise AssertionError('changed file accepted')
    require('SHA' in history(failure,'ERROR')['error'],'error detail')
    print('PASS generated positive/cash, 16 books, 6 effects, 18 pairs, partitions, UTC journal, SHA, immutable')

"""Fills on the same long side, exact exposure windows and frontier. No price inputs."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import re
import sys
import numpy as np
from series10.access import LOG,FOLDER,TEMP,append,sha

HISTORY=FOLDER.parent.parent/'science/S2/feasible417_01.jsonl'
PATHS=FOLDER.parent/'series09/INPUTS.csv'
PREV={HISTORY:'b1a027b2ab2fc98ab20a7cbc08995b95019e7286b1ce4574ef5c054dfa2a2206',
      PATHS:'af74b4bdd56252a1a488e586d0e81afac340bc454a10f03e54bb24a92eb693f2'}
SLOTS=1709*54


def schedule(books):
    spans=[]
    for b in books:
        for record in b[b['q']>0]:
            j,start,end=map(int,(record['j'],record['buy'],record['sell']))
            offset=54*int(record['day'])
            assert 0<=start<end and 0<=offset+start<offset+end<SLOTS and 0<=j<17
            early=-1
            for field,slot in [('trim_q','trim_sell'),('partial','early')]:
                if field in b.dtype.names and record[field]:
                    assert early<0
                    early=offset+int(record[slot])
            side=int(record['side']) if 'side' in b.dtype.names else 1
            spans.append((j,offset+start,offset+end,side,early))
    x=np.asarray(sorted(spans),dtype='<i8').reshape(-1,5)
    return sha256(x.tobytes()).hexdigest(),[r for r in spans if r[3]==1]


def add(mask,spans):
    for j,start,end,side,early in spans:
        mask[j,start:end]=True


def checked(run,pins,key):
    path=TEMP/run/key
    assert path.parent.parent==TEMP and sha(path)==pins[key]
    return path


def previous():
    assert all(sha(k)==v for k,v in PREV.items())
    data=list(map(json.loads,HISTORY.read_text().splitlines()))
    assert data[-1]['event']=='PASS'
    records=[r for r in data if r['event']=='ROUND']
    assignments=list(csv.DictReader(PATHS.open()))
    assert len(records)==len(assignments)==360
    old=[]
    slots=np.zeros((17,SLOTS),bool)
    rights=set()
    for source,r in zip(records,assignments):
        n=source['number']
        assert n==int(r['number'])==58+len(old)//3
        file=checked(r['run'],source['pins'],'base.npz')
        parts={}
        if 'base_parts.npz' in source['pins']:
            with np.load(checked(r['run'],source['pins'],'base_parts.npz')) as x:
                parts=dict(x)
        with np.load(file) as b:
            for k,rec in zip('ABC',source['arms']):
                if (n,k) in [(60,'C'),(96,'B'),(99,'C'),(109,'C'),(116,'C')]:
                    x=[parts['first'],parts['second']]
                else:
                    x=[v for h,v in sorted(parts.items()) if h.startswith(k) and h[1:].isdigit()] or [b[k]]
                digest,spans=schedule(x)
                assert rec['id']==str(n)+k and digest==rec['times'],(n,k)
                add(slots,spans)
                rights.update(spans)
                old.append(rec)
    return old,slots,rights


def frontier(rows):
    v=np.array([(r['annual_pct'],r['sharpe'],-r['drawdown_pct'],r['positive_pct']) for r in rows])
    assert np.isfinite(v).all()
    return [r.get('id',r.get('key')) for r,a in zip(rows,v)
            if not np.any((v>=a).all(axis=1)&(v>a).any(axis=1))]


def inspect(n,path):
    old,past,done=previous()
    past_entry={(j,x) for j,x,*_ in done}
    slots=np.zeros_like(past)
    busy=np.zeros_like(past)
    other=np.zeros_like(past)
    records={r['id']:r['output'] for r in map(json.loads,LOG.read_text().splitlines())
             if r['state']=='COMPLETE'}
    results=list(csv.DictReader((FOLDER/'RESULTS.csv').open()))
    assert len(results)==n
    all_fills=set()
    entries=set()
    rows=[]
    for i,r in enumerate(results,1):
        assert i==int(r['round'])
        proof=FOLDER/r['verification']
        assert sha(proof)==r['verification_sha256'] and sha(FOLDER/r['report'])==r['report_sha256']
        run,v=re.search(r'расчёт (\w+) и проверка (\w+) завершены',proof.read_text()).groups()
        def verify(key,name):
            return checked(key,records[key],name)
        doc=verify(run,'summary.json')
        assert json.loads(verify(v,'audit.json').read_text())['summary']==sha(doc)
        result=json.loads(doc.read_text())
        assert result['number']==417+i and result['decision']==r['decision']
        with np.load(verify(run,'signals.npz')) as file:
            days=file['days'].astype('datetime64[D]')
        years=(int((days[-1]-days[0]).astype(int))+1)/365.25
        assert len(days)==1709 and str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30'
        goal=440000*years
        with np.load(verify(run,'base.npz')) as src:
            b={k:a[a['q']>0] for k,a in src.items()}
        s=result['scenarios']
        for k,rhs,shift in result['pairs']:
            x=b[k]
            key=str(417+i)+k
            a=s['base']['arms'][k]
            t=s['base']['tests'][k]
            e=s['base']['extra'][k]
            nfill=len(x)
            digest,spans=schedule([x])
            rights=set(spans)
            starts={(j,start) for j,start,*_ in spans}
            assert len(starts)==len(rights)==len(x)
            ref=set(schedule([b[rhs]])[1])
            busy.fill(False)
            other.fill(False)
            add(busy,rights)
            add(other,ref)
            assert x['net'].sum()==round(a['net']*100)
            assert x['gross'].sum()==round(a['gross']*100)
            assert abs(a['net']+a['impact']+a['fee']-a['gross'])<1e-6
            cash=x['debit'].sum()/100
            pressure=x['over_in']|x['over_out']
            line=dict(key=key,pair=rhs,powered=int(t['powered']),goals=sum(t['goals']),count=nfill,
                      gross=a['gross'],fees=a['fee'],impact=a['impact'],net=a['net'],
                      turnover_debit=cash,goal=round(goal,2),short=round(goal-a['net'],2),
                      zero_cost_pct=a['gross']/(1.e5*years),
                      goal_per_buy=goal/nfill if nfill else None,
                      net_per_buy=a['net']/nfill if nfill else None,
                      gross_bp=a['gross']*1.e4/cash if cash else None,
                      cost_bp=(a['fee']+a['impact'])*1.e4/cash if cash else None,
                      needed_bp=goal*1.e4/cash if cash else None,
                      pressure=pressure.sum(),clean_net=x['net'][~pressure].sum()/100,
                      positive_gross=x['gross'][x['gross']>0].sum()/100,
                      positive_net=x['net'][x['net']>0].sum()/100,
                      paired=len(rights&ref),clock=busy.sum(),clock_shared=(busy&other).sum(),
                      unique_now=len(rights-all_fills),slots_new=(busy&~slots).sum(),filled_first=len(rights-done),entry_first=len(starts-past_entry),clock_first=(busy&~past).sum(),
                      index_early=e['market'][0],index_late=e['market'][1],
                      p=t['blocks']['21']['p'],triple=t['adjusted'])
            for col in ('sharpe','annual_pct','drawdown_pct','positive_pct','exposure_pct','free_annual_pct'):
                line[col]=a[col]
            for col in ('cut','delta_cut'):
                line[col]=min(min(s[env]['extra'][k][col]) for env in ('base','b7','late','joint','b12'))
            line.update(times=digest,updates=e['updates'],switches=e['switches'],
                        reference=r['report'],idle=a['idle_days'],bi_overlap=result['attribution'][k]['net'],
                        bi_separate=result['attribution'][k]['outside'],changes=e['vs_'+rhs]['daily'])
            rows.append(line)
            all_fills.update(rights)
            entries.update(starts)
            slots|=busy
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    groups={}
    for powered in (False,True):
        data=[r for r in old if r['powered'] or not powered]
        extra=[r for r in rows if r['powered'] or not powered]
        base,new=map(frontier,(data,data+extra))
        assert len(base)==(58 if powered else 77)
        groups[str(powered)]={'old':len(base),'now':len(new),'added':sorted(set(new)-set(base)),
                              'removed':sorted(set(base)-set(new))}
    return dict(frontier=groups,old_times=len({r['times'] for r in old}),
                overall_times=len({r['times'] for r in old+rows}),unique=len(all_fills),
                entries=len(entries),first_entries=len(entries-past_entry),new=len(all_fills-done),
                slots=int(slots.sum()),first_slots=int((slots&~past).sum()))


def main(n,suffix):
    assert __debug__ and n in (10,20,30,40) and re.fullmatch('[a-z]',suffix)
    name='ten'+str(n)+suffix
    log=Path(__file__).parent/(name+'.jsonl')
    dst=FOLDER/('TEN%d.csv'%n)
    assert not log.exists() and not dst.exists()
    inputs={f.name:h for f,h in PREV.items()}
    for f in (LOG,FOLDER/'RESULTS.csv',Path(__file__)):
        inputs[f.name]=sha(f)
    append(log,name,'START',number=n,inputs=inputs,purpose='signed schedules and marginal frontier')
    try:
        result=inspect(n,dst)
        assert inputs[LOG.name]==sha(LOG)
        append(log,name,'COMPLETE',result=result,table=sha(dst))
        print(result)
    except Exception as exc:
        append(log,name,'ERROR',error=repr(exc))
        raise


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])

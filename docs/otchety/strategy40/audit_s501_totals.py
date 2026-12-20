"""Reconcile the published aggregates only. The original ordinal failure is final."""
from math import fsum, isfinite
import json

from audit_c131 import HERE, demand, lines, read
from audit_s501_study import ACT, STUDY, EXTRA

ROOT=HERE/'S5/report01'
LOG='d90e3e1b40ce9b1d851a8e21cc98a2d9fc4217dec1ece313462981dca6f55248'
SOURCE='3654532c9912f8ffc110030e9836963b9aa584ac91d80e3642f8d8d2c0f16c81'
CTRL='4b97d731264bf202d6b794cde4540bcdcd3d8bdba5e2e7a1c957fd9d4bf77d02'
TARGET={'sh':1.28,'annual':1.8,'dd':-1.90,'days':57.8}


def aggregates():
    start,end=lines(read(ROOT/'published_R_01.jsonl',LOG))
    grant=json.loads(read(ROOT/'release01.json'))
    demand(start['scope']==grant and start['event']=='START' and end['event']=='SUCCESS'
           and start['calls']==end['calls']==grant['calls']==0 and len(end['files'])==27,'receipt')
    demand(grant['audit']==SOURCE and grant['grant']==STUDY and grant['permit']==ACT and
           grant['additional']==EXTRA and grant['strict_order']=='FAIL' and grant['advance'] is False,
           'publication scope')
    count=json.loads(read(HERE/'S501_COUNT_01.json',grant['count']))
    demand(count['N']==grant['N']==20608,'trial count')
    result={}
    for k,item in end['files'].items():
        raw=read(ROOT/'published_R_01'/(k+'.jsonl'),item['sha'])
        header,*chunks=lines(raw)
        fields=header['columns']
        demand(len(raw)==item['bytes'] and len(fields)==len(set(fields)) and
               all(len(row)==len(fields) for group in chunks for row in group),'schema')
        result[k]=[dict(zip(fields,row)) for group in chunks for row in group]
        demand(len(result[k])==header['rows']==item['rows'],'length')
    return result


def lookup(rows,*keys):
    values={tuple(r[k] for k in keys):r for r in rows}
    demand(len(values)==len(rows),'duplicate key')
    return values


def verify(data):
    control=lines(read(HERE/'S5/scores05_pair_01.jsonl',CTRL))[-1]['results']['author']
    baseline=control['C118:CTRL-S5']['normalized_cut_fullraw']
    clock=lookup(data['clock'],'book','part')
    margins=lookup(data['margins'],'book')
    slices=lookup(data['slices'],'book','group','label')
    deltas=lookup(data['differences'],'a','b','part')
    support=lookup(data['support'],'book','part')
    scores=lookup(data['scores'],'book')
    checks=[]
    def equal(x,y):
        demand(isfinite(x) and isfinite(y) and abs(x-y)<=2e-12,'arithmetic')
        checks.append(abs(x-y))
    gates={}
    for (book,),s in scores.items():
        total=slices[book,'total','R']
        primary=dict(sh=s['sh']>=1.5,positive=all(s[f'sh_{y}']>0 for y in range(2015,2022)),
                     w5=s['w5']>=.7,dd=s['dd']>=baseline['prosadka_pct'],measure=s['measure']<=baseline['mera'])
        for field,cut in TARGET.items():
            equal(s[field]-cut,margins[book,][field])
            demand(s['target_'+field]==(s[field]>=cut),'goal')
        demand(all(s['gate_'+k]==v for k,v in primary.items()),'primary')
        gates[book]=(sum(primary.values()),sum(s[k]>=v for k,v in TARGET.items()))
        daily=[v['dd'] for v in data['dd'] if v['book']==book and v['t']!='EW']
        demand(len(daily)==17 and s['trades']==total['buy'],'names')
        equal(fsum(daily)*100/17,s['dd'])
        equal(total['fee'],total['u']*.0005)
        equal(total['net'],fsum(total[k] for k in ('gn','gi','b','dv'))-total['fee'])
        equal(total['xs'],total['net']-total['rf'])
        equal(total['net'],total['profit']+total['loss'])
        parts=[clock[book,p] for p in ('R1','R2')]
        equal(total['net'],fsum(r['net'] for r in parts))
        equal(fsum(r['reduced'] for r in parts),fsum(r['k'] for r in parts))
        equal(s['removed'],sum(r['removed'] for r in parts))
    for (a,b,part),d in deltas.items():
        selected=['R1','R2'] if part=='R' else [part]
        for k in ['net','x','k','fee','clean','reduced']:
            equal(d['xs' if k=='x' else k],fsum(clock[a,p][k]-clock[b,p][k] for p in selected))
        if part=='R':
            left,right=[slices[book,'total','R'] for book in (a,b)]
            equal(d['gross'],d['net']+d['fee'])
            equal(d['gross']-d['gn']-d['gi']-d['dv'],left['b']-right['b'])
    for r in data['stage']:
        a,b,p=r['book'],r['control'],r['part']
        d,s=deltas[a,b,p],support[a,p]
        demand((r['reference'],r['target'])==gates[a] and r['coverage']==(s['status']=='SUPPORTED')
               and r['rotation']==(not a.startswith('E_') or s['replacement']=='SUPPORTED')
               and r['contrast']==(s['contrast'] is not None and s['contrast']>0)
               and r['money']==(min(d['net'],d['xs'],d['clean'])>0 and d['k']>=0),'stage')
    for n in (16,128):
        family=sorted([r for r in data['search'] if r['masks']==n],key=lambda r:r['raw'])
        demand(len(family)==3 and {r['book'] for r in family}==set('ABC'),'family')
        for j,r in enumerate(family):
            equal(r['raw'],r['n']/n)
            equal(r['maxT'],r['nmax']/n)
            equal(r['holm'],min(1,max((3-i)*v['raw'] for i,v in enumerate(family[:j+1]))))
            equal(r['search'],min(1,20608*r['raw']))
    demand(len(gates)==18 and len(data['stage'])==12,'coverage')
    return dict(gates=gates,checks=len(checks),maximum=max(checks),tables=len(data),
                rows=sum(map(len,data.values())),strict_order='FAIL',advance=False)


if __name__=='__main__':
    print(json.dumps(verify(aggregates()),sort_keys=True))

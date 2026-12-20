"""External verification of both signed S6-07 computations using only their receipts."""
import sys

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import C131, PRIMARY, TARGET, flags, object_data
from audit_s607_run import CHECK, PRIOR, PROOF, ROLES, baseline, digest, release
from audit_s607 import KEYS

PAIR = HERE/'S6/trajectory/pair_s607_01.jsonl'
ARMS = set(KEYS[1:])
CONTROLS=dict(A='Q AS AU AL AP', B='Q BH BL', C='Q CO CH')
MATCH=dict(A='AS AP', B='BH BL', C='CO CH')


def requirements(arm):
    payments=set()
    groups=set()
    for part in ('R1','R2'):
        groups.add(f'E_{arm}/REF/{part}/added')
        for metric in ('X','K'):
            payments.add(f'S6-07:E_{arm}~REF:{part}:{metric}')
        for prefix in ('','E_'):
            a=prefix+arm
            groups.add(f'{a}/TIME/{part}/prompt')
            payments.update(f'{a}:{part}:{z}_{m}' for z in ('day','prompt') for m in ('net','X'))
            if prefix:
                payments.add(f'{a}:{part}:vs_REF')
            for control in CONTROLS[arm].split():
                b=prefix+control
                labels=('both','bought_inside')
                groups.update(f'{a}/{b}/{part}/{label}' for label in (*labels,'right','bought_right'))
                payments.update(f'S6-07:{a}~{b}:{part}:{m}' for m in ('X','K'))
                if control in MATCH[arm].split():
                    payments.update(f'D_{axis}:{a}~{b}:{part}' for axis in ('move','net'))
                    groups.update(f'{a}/{b}/{part}/D_{s}' for s in ('left','right'))
    demand((len(payments),len(groups))==((78,102) if arm=='A' else (62,70)),'inventory')
    return payments,groups


def screen(record):
    r,results=record['report'],record['decision']
    demand(record['calls']==0 and (r['views'],r['tables'],r['positions'])==(29,538,493)
           and set(r['trades'])==set(r['long'])==ARMS and set(results)==set('ABC')
           and r['opportunities']==31042 and 0<=r['max_abs']<2e-12,'comparison')
    for k,n in r['trades'].items():
        days=r['long'][k]
        demand(type(n) is int and type(days) is int and 0<=days<=n,'trades and deadlines')
    out={}
    missing=dict(move=0,net=0)
    unstable_counts=dict(move=0,net=0)
    for a,d in results.items():
        keys,required=requirements(a)
        demand(set(d['books'])=={a,'E_'+a},'day and joint')
        levels={k:(flags(b['primary'],PRIMARY),flags(b['target'],TARGET)) for k,b in d['books'].items()}
        primary,target=levels['E_'+a]
        negative={k for k,v in d['books']['E_'+a]['primary'].items() if not v}
        demand(negative==set(d['failed']) and len(negative)==len(d['failed']),'primary flags')
        failed=set(d['insufficient'])
        demand(len(failed)==len(d['insufficient']) and failed<=required,'coverage')
        m=d['money']
        demand(set(m)==keys,'payments')
        unstable=set(d['unstable'])
        demand(len(unstable)==len(d['unstable']) and
               all(s in m and m[s] is not None and s.startswith(('D_move:','D_net:'))
                   for s in unstable),'sign instability')
        for label in unstable:
            unstable_counts[label[2:].split(':')[0]]+=1
        for k,v in m.items():
            if v is None and k.startswith(('D_move:','D_net:')):
                component,idx=k[2:].split(':',1)
                x,y,t=idx.replace('~',':').split(':')
                demand(all(f'{x}/{y}/{t}/D_{s}' in failed for s in ('left','right')),'empty cells')
                demand(m['D_'+('net' if component=='move' else 'move')+':'+idx] is None,'paired coverage')
                missing[component]+=1
            else:
                demand(type(v) is bool,'sign')
        positive=sum(value is True for value in m.values())
        stage='CONTINUE' if primary==5 and positive==len(keys) and not unstable else 'REJECT'
        if failed:
            stage='INSUFFICIENT'
        demand(d['stage']==stage and d['later']=='NOT_RUN'
               and d['all_targets'] is (target==4),'verdict')
        out[a]=dict(levels=levels,positive=positive,missing=len(failed),stage=stage)
    demand(sum(v['missing'] for v in out.values())==r['insufficient'] and
           r['move']['empty']==r['net']['empty'],'count consistency')
    for axis,absent in missing.items():
        stats=r[axis]
        demand(absent==stats['absent'] and absent<=stats['empty']<=516 and
               unstable_counts[axis]<=stats['unstable']<=516-stats['empty'],'support totals')
    demand((r['insufficient']==0)==(r['dates']>=20 and r['papers']>=5),'minimum coverage')
    return dict(rows=r['rows'],maximum=r['max_abs'],centers=out,opportunities=r['opportunities'],
                over6={k:n for k,n in r['long'].items() if n})


def fixtures():
    proof = lines(read(PROOF,CHECK))
    out = {}
    for item in proof[-3:-1]:
        mode = item['kind']
        events = lines(read(BASE/f'S607_test_{mode}_01.jsonl',item['sha']))
        demand(events[0]['history']==0 and events[-1]['event']=='PASS','trial')
        out[mode] = screen(events[-2])
    return out


def count(pin):
    c = object_data(read(HERE/'S607_COUNT_01.json',pin))
    demand(c['event']=='PASS' and c['previous']==PRIOR and c['N']==21134 and
           c['current']==dict(S5=9795,S6=11339),'counters')
    pubs = c['publications']
    demand([p['role'] for p in pubs]==list(ROLES) and len({i for p in pubs for i in p['ids']})==52,'IDs')
    _,seen=baseline()
    demand(len({p['receipt'] for p in pubs})==2,'identical publications')
    demand(all(i not in seen for p in pubs for i in p['ids']),'prior IDs reused')
    for p in pubs:
        demand(p['files']==613 and p['proof']==CHECK and len(p['ids'])==26 and p['strategy']=='S6'
               and p['grant']==digest(read(HERE/f"S607_{p['role']}_01.json")),'publication')
    return pubs


def pair(counter,pin):
    pubs = count(counter)
    act=read(HERE/'S607_RELEASE.md')
    release(act)
    grant = read(HERE/'S607_pair_01.json')
    rows = lines(read(PAIR,pin))
    demand([r['event'] for r in rows]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
                                        'COUNTS','MATCH','PASS'],'incomplete')
    runs = {p['role']:p['receipt'] for p in pubs}
    spec = dict(role='pair',attempt='01',round='S6-07:v1',calls=0,decision='GO',runs=runs,
                cutoff='2021-12-30',proof_sha256=CHECK,release_sha256=digest(act),
                out=PAIR.relative_to(HERE.parents[2]).as_posix(),before=dict(S5=9795,S6=11339,N=21134))
    demand(object_data(grant)==spec==rows[0]['spec'] and rows[0]['go']==digest(grant) and
           rows[0]['calls']==0 and rows[5]['before']==spec['before'],'grant binding')
    for entry,p in zip(rows[1:3],pubs):
        demand(all(entry[k]==p[k] for k in ('role','files','charged')) and
               entry['pin']==p['receipt'],'role binding')
    previous = lines(read(HERE/'S6/preflight/pair02.jsonl',C131))[3:5]
    demand(rows[3:5]==previous and all(len(r['witness'])==17 for r in previous),'reference')
    expected = {key for f in rows[-2]['decision'].values() for key in f['money'] if key.startswith('S6-07:')}
    c = rows[5]
    demand(c['denominator']==dict(B7=128,B4=16) and set(c['corrections'])=={'B7','B4'},'grids')
    for grid,values in c['corrections'].items():
        demand(len(values)==100 and set(values)==expected and
               set(values.values())=={c['denominator'][grid]},'adjusted sign counts')
    summary=screen(rows[-2])
    demand(not summary['over6'],'pause for deadline review')
    return summary


if __name__=='__main__':
    print(fixtures() if sys.argv[1:]==['fixtures'] else pair(*sys.argv[1:]))

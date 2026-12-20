"""External verification of both signed S6-05 computations using only their receipts."""
import sys

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import C131, PRIMARY, TARGET, flags, object_data
from audit_s605_run import CHECK, PRIOR, PROOF, ROLES, baseline, digest
from audit_s601_run import FIFTH

PAIR = HERE/'S6/conflict/pair_s605_01.jsonl'
ARMS = {k.split(':')[1] for k in FIFTH[1:]}
NESTED = dict(A='AU AD AJ AF', B='BU BJ BF', C='CM CX CY CF CG CS')
CONDITIONAL = dict(A='AJ AF', B='BF', C='CF CG CS')


def requirements(arm):
    groups = {b:'both right bought_inside bought_right' for b in NESTED[arm].split()}
    groups['ALL']='both right bought_inside bought_right'
    groups['REF']='left right bought_left bought_right'
    payments = set()
    for part in ('R1','R2'):
        payments.update(f'S6-05:{arm}~{b}:{part}:{metric}' for b in groups for metric in ('X','K'))
        payments.update(f'{arm}:{part}:{metric}' for metric in ('X','net'))
        payments.update(f'{arm}~{b}:{part}:D' for b in CONDITIONAL[arm].split())
    for b in CONDITIONAL[arm].split():
        groups[b]+=' D_left D_right'
    groups['orientation']='buy_minus buy_plus right_minus right_plus'
    required={f'{b}/{p}/{label}' for b,names in groups.items()
              for p in ('R1','R2') for label in names.split()}
    expected=dict(A=32,B=26,C=42)[arm]
    demand(len(payments)==expected and len(required)==expected*2,'arm catalogue')
    return payments,required


def screen(record):
    r,results=record['report'],record['decision']
    demand(record['calls']==0 and (r['views'],r['tables'],r['positions'])==(22,387,374)
           and set(r['trades'])==set(r['long'])==ARMS and set(results)==set('ABC')
           and 0<=r['max_abs']<2e-12,'comparison')
    for k,n in r['trades'].items():
        days=r['long'][k]
        demand(type(n) is int and type(days) is int and 0<=days<=n,'trades and deadlines')
    out={}
    missing=0
    for a,decision in results.items():
        keys,required=requirements(a)
        primary=flags(decision['primary'],PRIMARY)
        target=flags(decision['target'],TARGET)
        failed=set(decision['insufficient'])
        demand(len(failed)==len(decision['insufficient']) and failed<=required,'coverage')
        m=decision['money']
        demand(set(m)==keys,'payments')
        for k,v in m.items():
            if v is None and k.endswith(':D'):
                peer,part=k.split('~')[1].split(':')[:2]
                demand(all(f'{peer}/{part}/D_{s}' in failed for s in ('left','right')),'empty cells')
                missing+=1
            else:
                demand(type(v) is bool,'sign')
        positive=sum(value is True for value in m.values())
        stage='CONTINUE' if primary==5 and positive==len(keys) else 'REJECT'
        if failed:
            stage='INSUFFICIENT'
        demand(decision['stage']==stage and decision['later']=='NOT_RUN'
               and decision['all_targets'] is (target==4),'verdict')
        out[a]=dict(primary=primary,targets=target,positive=positive,missing=len(failed),stage=stage)
    demand(sum(v['missing'] for v in out.values())==r['insufficient']
           and missing<=r['absent']<=missing+2,'support totals')
    demand((r['insufficient']==0)==(r['dates']>=20 and r['papers']>=5),'minimum coverage')
    return dict(rows=r['rows'],maximum=r['max_abs'],centers=out,opportunities=r['opportunities'],
                over6={k:n for k,n in r['long'].items() if n})


def fixtures():
    proof = lines(read(PROOF,CHECK))
    out = {}
    for item in proof[-3:-1]:
        mode = item['kind']
        events = lines(read(BASE/f'S605_test_{mode}_01.jsonl',item['sha']))
        demand(events[0]['history']==0 and events[-1]['event']=='PASS','trial')
        out[mode] = screen(events[-2])
    return out


def count(pin):
    c = object_data(read(HERE/'S605_COUNT_01.json',pin))
    demand(c['event']=='PASS' and c['previous']==PRIOR and c['N']==20926 and
           c['current']==dict(S5=9691,S6=11235),'counters')
    pubs = c['publications']
    demand([p['role'] for p in pubs]==list(ROLES) and len({i for p in pubs for i in p['ids']})==38,'IDs')
    prior,seen=baseline()
    demand(all(i not in seen for p in pubs for i in p['ids']),'prior IDs reused')
    for p in pubs:
        demand(p['files']==448 and p['proof']==CHECK and len(p['ids'])==19 and p['strategy']=='S6'
               and p['grant']==digest(read(HERE/f"S605_{p['role']}_01.json")),'publication')
    return pubs


def pair(counter,pin):
    pubs = count(counter)
    grant = read(HERE/'S605_pair_01.json')
    rows = lines(read(PAIR,pin))
    demand([r['event'] for r in rows]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
                                        'COUNTS','MATCH','PASS'],'incomplete')
    runs = {p['role']:p['receipt'] for p in pubs}
    spec = dict(role='pair',attempt='01',round='S6-05:v1',calls=0,decision='GO',runs=runs,
                cutoff='2021-12-30',proof_sha256=CHECK,release_sha256=digest(read(HERE/'S605_RELEASE.md')),
                out=PAIR.relative_to(HERE.parents[2]).as_posix(),before=dict(S5=9691,S6=11235,N=20926))
    demand(object_data(grant)==spec==rows[0]['spec'] and rows[0]['go']==digest(grant) and
           rows[0]['calls']==0 and rows[5]['before']==spec['before'],'grant binding')
    for entry,p in zip(rows[1:3],pubs):
        demand(all(entry[k]==p[k] for k in ('role','files','charged')) and
               entry['pin']==p['receipt'],'role binding')
    previous = lines(read(HERE/'S6/preflight/pair02.jsonl',C131))[3:5]
    demand(rows[3:5]==previous and all(len(r['witness'])==17 for r in previous),'reference')
    expected = {key for f in rows[-2]['decision'].values() for key in f['money'] if key.startswith('S6-05:')}
    c = rows[5]
    demand(c['denominator']==dict(B7=128,B4=16) and set(c['corrections'])=={'B7','B4'},'grids')
    for grid,values in c['corrections'].items():
        demand(len(values)==76 and set(values)==expected and
               set(values.values())=={c['denominator'][grid]},'adjusted sign counts')
    return screen(rows[-2])


if __name__=='__main__':
    print(fixtures() if sys.argv[1:]==['fixtures'] else pair(*sys.argv[1:]))

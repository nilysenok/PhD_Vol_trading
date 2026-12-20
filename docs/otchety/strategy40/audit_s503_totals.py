"""Reconcile released S5-03 aggregates, with no individual trades or source candles."""
from fractions import Fraction
import json
from math import fsum, isfinite
import re
import sys

from audit_s501_totals import CTRL,TARGET,lookup
from audit_s502_totals import contrast
from audit_s503_study import AXES, BASE, BOOKS, FIELDS, HERE, KNOWN, PAIRS, ROLES, WITNESS
from audit_s503_run import decode, demand, digest, lines, read

PROOF = '67bf44d3a549c79ed0d42fb539d4ad891a88314052981373a43cb0e70f575e42'
DIR = HERE/'S5/report03'
PARTS = ('R1','R2')


def published(mode,pin,grants=()):
    real = mode=='R'
    name = 'published503_'+mode+'_01'
    root = DIR if real else BASE
    a,z = lines(read(root/(name+'.jsonl'),pin))
    demand(a['event']=='START' and z['event']=='SUCCESS' and a['calls']==z['calls']==0,'receipt')
    if real:
        release,count,study,act = grants
        spec = decode(read(DIR/'release01.json',release))
        demand(a['scope']==spec and a['approval']==release and spec['decision']=='GO' and spec['trial']=='01'
               and spec['round']=='S503' and spec['mode']=='R' and spec['calls']==0
               and spec['grant']==act and spec['audit']==study and spec['count']==count,'scope')
        counts = decode(read(HERE/'S503_COUNT_01.json',count))
        demand(counts['current']==dict(S5=9587,S6=11157) and counts['event']=='PASS'
               and counts['N']==spec['N']==20744,'N')
    else:
        demand(a['scope']==dict(mode=mode,N=None,trial='02',audit=WITNESS[mode])
               and a['approval'] is None,'fixture')
    demand(a['code']=={p.name:digest(read(p)) for p in DIR.glob('*.py')},'report code')
    demand(set(z['files'])==FIELDS|{'search','stage','margins','dominance'},'file set')
    demand(z['graph']==('FRONT_DISAGREEMENT' if mode=='matrix' else 'AGREE'),'graph conclusion')
    demand(sum(m['bytes'] for m in z['files'].values())<=z['charged']<z['used']<16*2**20,'size')
    folder = root/name
    demand({p.name for p in folder.iterdir()}=={k+'.jsonl' for k in z['files']},'directory')
    tables = {}
    for key,meta in z['files'].items():
        raw = read(folder/(key+'.jsonl'),meta['sha'])
        header,*chunks = lines(raw)
        columns = header['columns']
        demand(len(columns)==len(set(columns)) and len(raw)==meta['bytes']
               and all(len(row)==len(columns) for group in chunks for row in group),'schema')
        tables[key] = [dict(zip(columns,row)) for group in chunks for row in group]
        demand(meta['rows']==header['rows']==len(tables[key]),'length')
    witness = HERE/'S5/study03'/('study503_'+mode+'_'+a['scope']['trial']+'.jsonl')
    evidence = lines(read(witness,a['scope']['audit']))
    demand(evidence[-1]['event']=='SUCCESS' and evidence[-1]['graph']['status']==z['graph'],
           'study outcome')
    bind_relations(tables['dominance'],evidence)
    return tables


def bind_relations(rows,evidence):
    axes = ('sh','annual','dd','days')
    data = lookup(rows,'a','b')
    ordered = [v for event in evidence if event['event']=='RELATIONS' for v in event['rows']]
    demand(len(ordered)==len(data)==len(PAIRS) and set(data)==PAIRS,'scope')
    demand({(q['target'],q['other']) for q in ordered}==PAIRS,'relation keys')
    for q in ordered:
        row = data[q['target'],q['other']]
        for role in ROLES:
            demand(row[role] is q[role]['edge'] and
                   [row[role+'_'+k] for k in axes]==q[role]['diff'],'signed differences')
        demand(row['unanimous'] is q['unanimous'] and row['status']==q['status'],'signed decision')


def frontier(data,mode):
    scores = lookup(data['scores'],'book')
    graph = lookup(data['dominance'],'a','b')
    demand(set(graph)==PAIRS,'ordered pairs')
    disagreement = set()
    for (a,b),row in graph.items():
        for role in ROLES:
            fields = [role+'_'+k for k in AXES]
            diffs = [Fraction(row[k]) for k in fields]
            if role=='author':
                demand(diffs==[Fraction(scores[b,][k])-Fraction(scores[a,][k]) for k in AXES],'axes')
            demand(all(str(-d)==graph[b,a][k] for d,k in zip(diffs,fields)),'reverse')
            demand(row[role] is (min(diffs)>=0 and max(diffs)>0),'edge')
        agreed = row['author']==row['independent']
        if not agreed:
            disagreement.add((a,b))
            demand(not row['author'] and row['independent'] and row['independent_annual']=='0'
                   and Fraction(row['author_annual'])==Fraction(-1,2**(47 if a=='E_AR' else 52)),'gap')
        demand(row['unanimous'] is (agreed and row['author']) and
               row['status']==('AGREE' if agreed else 'FRONT_DISAGREEMENT'),'consensus')
    demand(disagreement==(KNOWN if mode=='matrix' else set()),'conflicts')
    for target in BOOKS[1:]:
        above = {b for (a,b),row in graph.items() if a==target and row['author']}
        s = scores[target,]
        demand(s['dominated']==len(above) and set(filter(None,s['superior'].split(',')))==above,'front')
    return len(disagreement)


def verify(data,mode):
    real = mode=='R'
    conflicts = frontier(data,mode)
    def equal(x,y):
        error = abs(x-y)
        demand(isfinite(error) and error<=2e-12,(x,y))
        errors.append(error)
    if real:
        controls = lines(read(HERE/'S5/scores05_pair_01.jsonl',CTRL))[-1]['results']['author']
        ctrl = controls['C118:CTRL-S5']['normalized_cut_fullraw']
    errors = []
    clock = lookup(data['clock'],'book','part')
    margins = lookup(data['margins'],'book')
    scores = lookup(data['scores'],'book')
    slices = lookup(data['slices'],'book','group','label')
    delta = lookup(data['differences'],'a','b','part')
    support = lookup(data['support'],'book','part')
    signs = {k:contrast(r) for k,r in support.items()}
    gates = {}
    contrasts = ('A B C A_visits B_visits C_visits AP BP CQ CP CP_direct CP_reverse '
                 'A_B A_C B_C').split()
    demand(set(scores)=={(k,) for k in BOOKS} and
           set(support)=={(tag+v,p) for tag in ('','E_') for v in contrasts for p in PARTS},'scope')
    omissions = lookup(data['exclusions'],'book','part','excluded')
    names = {r['t'] for r in data['dd'] if r['t']!='EW'}
    years = dict(R1=range(2015,2019),R2=range(2019,2022))
    demand(len(names)==17 and len(omissions)==1230 and
           set(omissions)=={(b,p,k) for b,p in support for k in names|set(map(str,years[p]))},'omissions')
    for q in omissions.values():
        contrast(q)
    for book in BOOKS:
        s = scores[book,]
        whole = slices[book,'total','R']
        demand(s['trades']==whole['buy'] and whole['dates']*17==whole['observations'],'observations')
        for field,cut in TARGET.items():
            equal(s[field]-cut,margins[book,][field])
            demand(s['target_'+field]==(s[field]>=cut),'target')
        tests = dict(sh=s['sh']>=1.5,positive=all(s[f'sh_{y}']>0 for y in range(2015,2022)),w5=s['w5']>=.7)
        if real:
            tests.update(dd=s['dd']>=ctrl['prosadka_pct'],measure=s['measure']<=ctrl['mera'])
        demand(all(s['gate_'+k]==v for k,v in tests.items()),'primary')
        if not real:
            for flag in ('dd','measure'):
                bit = s['gate_'+flag]
                demand(bit is None if mode=='matrix' else bit in (0,1),'synthetic reference')
                if bit is not None:
                    tests[flag] = bit
        gates[book] = [sum(tests.values()) if len(tests)==5 else None,
                       sum(s[k]>=v for k,v in TARGET.items())]
        dd = [r['dd'] for r in data['dd'] if r['book']==book and r['t']!='EW']
        demand(len(dd)==17,'drawdowns')
        equal(fsum(dd)*100/17,s['dd'])
        equal(whole['fee'],whole['u']*.0005)
        equal(whole['net'],fsum(whole[k] for k in ('gn','gi','b','dv'))-whole['fee'])
        equal(whole['xs'],whole['net']-whole['rf'])
        equal(whole['net'],whole['profit']+whole['loss'])
        for t,m in [('net','net'),('xs','x'),('fee','fee')]:
            equal(whole[t],fsum(clock[book,p][m] for p in PARTS))
        equal(s['removed'],sum(clock[book,p]['removed'] for p in PARTS))
        equal(fsum(clock[book,p]['k'] for p in PARTS),fsum(clock[book,p]['reduced'] for p in PARTS))
    for (a,b,part),d in delta.items():
        for k in ('net','x','k','fee','clean','reduced'):
            expected = fsum(clock[a,p][k]-clock[b,p][k] for p in (PARTS if part=='R' else (part,)))
            equal(d['xs' if k=='x' else k],expected)
    stages = lookup(data['stage'],'book','part')
    demand(len(stages)==12,'stages')
    for prefix in ('','E_'):
        for idea in 'ABC':
            a = prefix+idea
            b = a+'R'
            for p in PARTS:
                row = stages[a,p]
                for key,label in ((a,''),(a+'_visits','visits')):
                    sign = signs[key,p]
                    val = None if sign is None else (sign>0)-(sign<0)
                    demand(row[label or 'coverage']==support[key,p]['status'] and
                           row['visits_sign' if label else 'sign']==val,'matched result')
                ready = positive = None
                if idea=='C':
                    keys = [(prefix+k,p) for k in ('CP','CP_direct','CP_reverse')]
                    ready = all(support[k]['status']=='SUPPORTED' for k in keys)
                    if all(signs[k] is not None for k in keys):
                        positive = min(signs[k] for k in keys)>0
                demand(row['record_coverage'] is ready and row['record_positive'] is positive,'record')
                demand(row['control']==b and row['target']==gates[a][1]
                       and row['reference']==gates[a][0],'gate')
                for k in ('net','x','k','clean'):
                    equal(row[k],delta[a,b,p]['xs' if k=='x' else k])
                for check,rival in [('money',b),('pooled',a+'P'),('simple',prefix+'Q'),('evening','E_REF')]:
                    if check=='evening' and not prefix:
                        demand(row[check] is None,'day')
                        continue
                    d = delta[a,rival,p]
                    demand(row[check] is (min(d['net'],d['xs'],d['clean'])>0 and d['k']>=0),check)
    family = lookup(data['maxT'],'book','masks')
    demand(len(data['search'])==len(family)==6,'search size')
    for n in (16,128):
        tests = sorted((r for r in data['search'] if r['masks']==n),key=lambda r:r['raw'])
        demand(len(tests)==3 and {r['book'] for r in tests}==set('ABC'),'family')
        for i,r in enumerate(tests):
            source = family[r['book'],n]
            demand(1<=r['n']<=r['nmax']<=n and all(source[k]==r[k] for k in
                   ('n','nmax','observed','holm')),'mask counts')
            demand(source['attempts']==r['N']==(20744 if real else None) and
                   r['binary']==((20*20744-1).bit_length() if real else None) and
                   source['guard']==r['search'],'search count')
            equal(r['raw'],r['n']/n)
            equal(r['maxT'],r['nmax']/n)
            equal(r['holm'],min(1,max((3-j)*t['raw'] for j,t in enumerate(tests[:i+1]))))
            if real:
                equal(r['search'],min(1,20744*r['raw']))
    return dict(checks=len(errors),maximum=max(errors),tables=len(data),rows=sum(map(len,data.values())),
                conflicts=conflicts,gates=gates if real else None,supported=sum(r['status']=='SUPPORTED' for r in support.values()))


if __name__=='__main__':
    args = sys.argv[1:]
    if args==['fixtures']:
        trial = lines(read(HERE/'S5/audit03/synthetic01.jsonl',PROOF))
        demand([x['event'] for x in trial]==['START','PAIR','PAIR','PAIR','SUCCESS'] and
               all(x['calls']==0 for x in trial),'proof')
        proof = trial[0]['pairs']
        demand(set(proof)=={'cash','positive','matrix'},'fixtures')
        for mode,pin in proof.items():
            print(mode,verify(published(mode,pin),mode))
    else:
        demand(len(args)==5 and all(re.fullmatch('[a-f0-9]{64}',a) for a in args),
               'fixtures | EXPORT RELEASE COUNT STUDY ACT')
        print(json.dumps(verify(published('R',args[0],args[1:]),'R'),sort_keys=True))

"""Reconcile released S5-02 aggregates, with no individual trades or source candles."""
from fractions import Fraction
import json
from math import fsum, isfinite
import re
import sys

from audit_s501_totals import CTRL,TARGET,lookup
from audit_s502 import BASE, BOOKS, HERE, demand, lines, read
from audit_s502_pair import FIELDS, WITNESS, decode

EXPORTS = {
    'cash':'7703b2b694ed057f335f7ca34336882720ed970c892c2cf6e04bcfc8dd2dc69b',
    'positive':'5df30a088e4b942424cfd4221968bdcf9d8608971b7d9d25348fcab057d62fc0',
    'matrix':'ccf47e4ef75f1f7ed1dcb5e7dfc5ae98dbe3a3e5030e6f068e8dcdf493890147',
}
DIR = HERE/'S5/report02'
PARTS = ('R1','R2')


def published(mode,pin,grants=()):
    real = mode=='R'
    name = 'published502_'+mode+'_01'
    root = DIR if real else BASE
    a,z = lines(read(root/(name+'.jsonl'),pin))
    demand(a['event']=='START' and z['event']=='SUCCESS' and a['calls']==z['calls']==0,'receipt')
    if real:
        release,count,study,act = grants
        spec = decode(read(DIR/'release01.json',release))
        demand(a['scope']==spec and a['approval']==release and spec['decision']=='GO'
               and spec['round']=='S502' and spec['mode']=='R' and spec['calls']==0
               and spec['grant']==act and spec['audit']==study and spec['count']==count,'scope')
        counts = decode(read(HERE/'S502_COUNT_01.json',count))
        demand(counts['current']==dict(S5=9539,S6=11133) and counts['event']=='PASS'
               and counts['N']==spec['N']==20672,'N')
    else:
        demand(a['scope']==dict(mode=mode,N=None,trial='02',audit=WITNESS[mode])
               and a['approval'] is None,'fixture')
    demand(set(z['files'])==FIELDS|{'search','stage','margins'},'file set')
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
    return tables


def contrast(row):
    for side in ('yes','no'):
        full = row[side+'_raw_n']
        taken = row[side+'_matched_n']
        demand(0<=taken<=full and row[side+'_loss']==(1-taken/full if full else None),'fraction')
        demand(0<=row['weight']<=taken,'common weight')
    eligible = all(row[side+'_matched_dates']>=20 and row[side+'_matched_tickers']>=5
                   for side in ('yes','no'))
    demand(row['status']==('SUPPORTED' if eligible else 'INSUFFICIENT'),'support')
    if not row['weight']:
        demand(row['common']==0 and not eligible and
               all(row[k] is None for k in ('num','den','sign','contrast')),'empty stratum')
        return None
    v = Fraction(int(row['num']),int(row['den']))
    demand(row['common']>0 and (str(v.numerator),str(v.denominator))==(row['num'],row['den'])
           and float(v)==row['contrast'] and (v>0)-(v<0)==row['sign'],'sign')
    return v


def verify(data,real):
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
    demand(len(scores)==20 and len(support)==36,'scope')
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
        gates[book] = [sum(tests.values()) if real else None,sum(s[k]>=v for k,v in TARGET.items())]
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
    for prefix in ('','E_'):
        for idea,control in zip('ABC',('AQ','BU','CW')):
            a,b = prefix+idea,prefix+control
            for p in PARTS:
                row = stages[a,p]
                keys = [(a,p)]+([(prefix+'B_high',p)] if idea=='B' else [])
                ready = all(support[k]['status']=='SUPPORTED' for k in keys)
                positive = None if any(signs[k] is None for k in keys) else all(signs[k]>0 for k in keys)
                d = delta[a,b,p]
                money = min(d['net'],d['xs'],d['clean'])>0 and d['k']>=0
                demand(row['control']==b and row['coverage']==ready and row['positive']==positive
                       and row['money']==money and row['target']==gates[a][1],'gate')
                if real:
                    demand(row['reference']==gates[a][0],'reference')
                if prefix:
                    ref = delta[a,'E_REF',p]
                    demand(row['rotation']==support[a,p]['replacement'] and
                           row['evening']==(min(ref[k] for k in ('net','xs','k'))>=0),'evening')
    for n in (16,128):
        tests = sorted((r for r in data['search'] if r['masks']==n),key=lambda r:r['raw'])
        demand(len(tests)==3 and {r['book'] for r in tests}==set('ABC'),'family')
        for i,r in enumerate(tests):
            equal(r['raw'],r['n']/n)
            equal(r['maxT'],r['nmax']/n)
            equal(r['holm'],min(1,max((3-j)*t['raw'] for j,t in enumerate(tests[:i+1]))))
            if real:
                equal(r['search'],min(1,20672*r['raw']))
    return dict(checks=len(errors),maximum=max(errors),tables=len(data),rows=sum(map(len,data.values())),
                gates=gates if real else None,supported=sum(r['status']=='SUPPORTED' for r in support.values()))


if __name__=='__main__':
    args = sys.argv[1:]
    if args==['fixtures']:
        for mode,pin in EXPORTS.items():
            print(mode,verify(published(mode,pin),False))
    else:
        demand(len(args)==5 and all(re.fullmatch('[a-f0-9]{64}',a) for a in args),
               'fixtures | EXPORT RELEASE COUNT STUDY ACT')
        print(json.dumps(verify(published('R',args[0],args[1:]),True),sort_keys=True))

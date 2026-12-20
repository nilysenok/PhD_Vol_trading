"""Frozen conditional contrasts and complete money pairs. Fills precede matching."""
from collections import Counter, defaultdict
import math
import pandas as pd
from candidate.agreement import positions,blocked
from candidate.support import Case,count,one_part,verify
from capital05_money import WEIGHT
from conditional.schedule05 import address
from r05_adapter import require, PAPERS
from s502.exact import mean_gap, integer_gap
from s502.coverage import common_fill
from s504.schema import SLOTS,DAY

BASE=dict(T='Q',A='AT',B='BI',B_N='BN',B_acc='BA',C='CX',C_L='CL',C_H='CH',
          A_T='T',B_T='T',C_T='T',A_B='T',A_C='T',B_C='T')
EXTRAS={**{k+'_'+v:k for k in 'ABC' for v in ('er','atr')},
        'A_mask':'A','A_all':'A','A_grid':'A','B_down':'B','B_up':'B_N'}
LABELS=tuple(BASE)+tuple(EXTRAS)
DUAL={'A_B','A_C','B_C'}
CONTROLS=dict(A=('AT','T','Q'),B=('BI','BN','BA','T','Q'),C=('CX','CL','CH','T','Q'))
MONEY=tuple((pre+k,pre+c) for pre in ('','E_') for k,v in dict(CONTROLS,T=('Q',)).items()
            for c in v)+tuple(('E_'+k,'E_REF') for k in 'ABC')
require(len(LABELS)==len(set(LABELS))==25 and len(set(MONEY))==31,'contrast count')


def matched(rows):
    one_part(rows)
    require(len(set((q.paper,q.date) for q in rows))==len(rows),'duplicated key')
    grouped=defaultdict(lambda:[[],[]])
    for q in rows:
        require(type(q.money) is float and math.isfinite(q.money) and q.paper in PAPERS and
                type(q.allowed) is bool and q.slot in SLOTS,'case fields')
        grouped[q.stratum][int(q.allowed)].append(q)
    valid=[g for g in grouped.values() if all(g)]
    before=[count([q for q in rows if q.allowed==k]) for k in (0,1)]
    after=[count([q for g in valid for q in g[k]]) for k in (0,1)]
    w=sum(min(len(a),len(b)) for a,b in valid)
    enough=all(g['dates']>=20 and g['tickers']>=5 for g in after)
    result=dict(raw=before,matched=after,loss=[1-b['n']/a['n'] if a['n'] else None
                                            for a,b in zip(before,after)],weight=w,
                cells=len(grouped),common=len(valid),status='SUPPORTED' if enough else 'INSUFFICIENT')
    independent=verify(rows)
    old=independent.pop('contrast')
    require(result==independent,'coverage mismatch')
    ratio=mean_gap(rows)
    require(ratio==integer_gap(rows) and (ratio is None)==(w==0),'fraction mismatch')
    sign=contrast=None
    if ratio is not None:
        n,d=ratio
        sign=(n>0)-(n<0)
        contrast=n/d
        require(d>0 and math.gcd(n,d)==1 and (contrast>0)-(contrast<0)==sign and
                abs(contrast-old/WEIGHT)<=2e-12,'contrast scale')
    return dict(result,contrast=contrast,sign=sign,ratio=list(map(str,ratio)) if ratio else None)


def letters(label):
    key=EXTRAS.get(label,label)
    require(key in BASE,'unknown contrast')
    return tuple(key.split('_')) if key in DUAL else (key[0],)


def layers(f,key):
    if key=='T':
        return (f.depth,)
    require(f.band in range(1,5),'outside T')
    cols=(f.depth,f.band if key.endswith('_atr') else 1+int(f.band>2))
    if 'A' in letters(key):
        require(f.n>=12 and f.spread,'panel support')
        cols+=int(f.n==16),f.spread
    if key.endswith('_er'):
        cols+=f.efficiency,
    if key=='A_mask':
        cols+=f.mask,
    if key=='B_down':
        cols+=f.down1,f.down2
    if key=='B_up':
        cols+=f.up1,f.up2
    return cols


def eligible(f,key):
    if key=='T':
        return ''
    if not f.band:
        return 'BELOW_T'
    for k in letters(key):
        if k=='A':
            if f.n<12:
                return 'PANEL'
            if not f.spread:
                return 'SPREAD_EDGE'
            if key=='A_all' and f.n!=16:
                return 'PARTIAL_PANEL'
            if key=='A_grid' and f.mask!=f.continuous:
                return 'PARTIAL_PREFIX'
        if k=='B' and not (f.up1 and f.down1):
            return 'NO_SWING'
        if k=='C':
            if not f.higher:
                return 'NO_CH'
            require(f.grid in ('OPEN','EMPTY'),'unverified price grid')
            if f.grid!='OPEN':
                return 'GRID_EDGE'
    return ''


def sample(key,result,label,books):
    d,p=key
    base=BASE[EXTRAS.get(label,label)]
    active=letters(label)
    frames=(base,*active)
    ident=p,d.isoformat(),False
    dec=result.decisions
    f=result.facts
    for name in frames:
        require((ident in books[name][0])==(dec[name].status=='ELIGIBLE'),'decision mismatch')
    if dec[base].status!='ELIGIBLE':
        require(all(dec[k].status!='ELIGIBLE' for k in frames),'centre outside base')
        return 'BASE_'+dec[base].status,None
    when=pd.Timestamp(address(d,f.t+1))
    row=books[base][0][ident]
    require(row[0].known==when and dec[base].target in (f.t+2,f.t+3) and
            row[0].target==address(d,dec[base].target),'control time')
    if row[1] is None:
        return 'CONTROL_'+row[0].result,None
    denied=eligible(f,label)
    if denied:
        return denied,None
    yes=[dec[k].status=='ELIGIBLE' for k in active]
    if len(yes)==2 and yes[0]==yes[1]:
        return 'BOTH' if yes[0] else 'NEITHER',None
    for name,on in zip(active,yes):
        if blocked(books[name][1],p,when):
            return 'PRIOR_'+name,None
        if on:
            other=books[name][0][ident]
            require(other[1] is not None and other[0].target==row[0].target,'unexplained missed fill')
            common_fill(other,row,when)
            require(other[1].rezultat==row[1].rezultat,'different campaign')
    return ('ACCEPT' if yes[0] else 'EXCLUDE'),Case(
        d.isoformat(),p,f.t,layers(f,label),yes[0],float(row[1].rezultat))


def partition(signals,books):
    entries={k:positions(v) for k,v in books.items()}
    for prefix in ('','E_'):
        scope={k:entries[prefix+k] for k in DAY}
        for part in ('R1','R2'):
            parts={k:[] for k in LABELS}
            flows={k:Counter() for k in LABELS}
            for key,signal in signals.items():
                if (key[0].year<=2018)!=(part=='R1'):
                    continue
                if not signal.facts.t:
                    for label in LABELS:
                        flows[label]['BASE_NO_EVENT']+=1
                    continue
                for label in LABELS:
                    reason,row=sample(key,signal,label,scope)
                    flows[label][reason]+=1
                    if row is not None:
                        parts[label].append(row)
            yield prefix,part,parts,flows


def evaluate(signals,books):
    results={}
    for prefix,part,parts,flows in partition(signals,books):
        for label in LABELS:
            results[prefix+label+'_'+part]=dict(flow=dict(flows[label]),**matched(parts[label]))
    require(len(results)==100,'incomplete conditional coverage')
    return results

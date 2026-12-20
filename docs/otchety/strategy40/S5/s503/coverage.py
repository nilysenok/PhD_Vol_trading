"""Both orders, matching visit counts and the record on actual purchased controls."""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import pandas as pd

from candidate.agreement import positions,blocked
from candidate.support import Case, count, one_part, verify
from capital05_money import WEIGHT
from conditional.schedule05 import address
from r05_adapter import require, PAPERS
from s502.exact import mean_gap, integer_gap
from s502.coverage import common_fill
from s503.schema import SLOTS, PAIRS

BASES={'AP':'Q','BP':'Q','CQ':'Q','CP':'CQ'}
ORDER={'A':'AP','B':'BP','C':'CP'}
CONTROLS={**ORDER,**BASES}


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


def layers(f,key,detailed=False):
    terms=(f.depth,f.zone)
    if key=='CP':
        return terms+(int(f.word.rindex('D')<f.word.rindex('L')),)
    if detailed:
        return terms+tuple(f.word.count(k) for k in PAIRS[key])
    return terms


def sample(key,result,idea,books):
    """Use one opportunity per day. Contrast at fixed order-independent execution."""
    d,p=key
    base=CONTROLS[idea]
    frames=[base,idea]+([idea+'R'] if idea in ORDER else [])
    ident=p,d.isoformat(),False
    dec=result.decisions
    f=result.facts
    for name in frames:
        require((ident in books[name][0])==(dec[name].status=='ELIGIBLE'),'decision mismatch')
    if dec[base].status!='ELIGIBLE':
        require(all(dec[k].status!='ELIGIBLE' for k in frames),'centre outside base')
        return 'BASE_'+dec[base].status,None
    left=dec[idea].status=='ELIGIBLE'
    if idea in ORDER:
        require(left!=(dec[idea+'R'].status=='ELIGIBLE'),'order partition')
    received=books[base][0][ident]
    when=pd.Timestamp(address(d,f.t+1))
    require(received[0].known==when and dec[base].target in (f.t+2,f.t+3),'clock mismatch')
    if received[1] is None:
        return 'CONTROL_'+received[0].result,None
    for name in frames:
        if blocked(books[name][1],p,when):
            return 'PRIOR_'+name,None
        if name!=base and ident in books[name][0]:
            other=books[name][0][ident]
            if other[1] is None:
                return name+'_'+other[0].result,None
            common_fill(other,received,when)
            require(abs(other[1].rezultat-received[1].rezultat)<=2e-12,'different campaign')
    if idea=='CP' and f.grid!='BOTH':
        require(f.grid in ('AUTO_U','AUTO_BIN','NEVER_BIN','GRID_HIT','GRID_MISS'),'unknown grid')
        return f.grid,None
    return ('DIRECT' if left else 'REVERSE' if idea in ORDER else 'DECLINED'),Case(
        d.isoformat(),p,f.t,layers(f,idea),left,float(received[1].rezultat))


def divide(rows,signals,idea):
    out={'base':matched(rows)}
    if idea in ORDER:
        refined=[]
        for q in rows:
            f=signals[pd.Timestamp(q.date).date(),q.paper].facts
            refined.append(replace(q,layers=layers(f,idea,True)))
        out['visits']=matched(refined)
    if idea=='CP':
        for k,o in enumerate(['reverse','direct']):
            out[o]=matched([q for q in rows if q.layers[-1]==k])
    return out


def evaluate(signals,books):
    result={}
    entries={k:positions(v) for k,v in books.items()}
    for prefix in ('','E_'):
        scope={k.removeprefix(prefix):v for k,v in entries.items() if k.startswith('E_')==bool(prefix)}
        for part in ('R1','R2'):
            parts={k:[] for k in CONTROLS}
            flows={k:Counter() for k in CONTROLS}
            pairwise={(x,y):[] for x,y in [('A','B'),('A','C'),('B','C')]}
            for key,signal in signals.items():
                if (key[0].year<=2018)!=(part=='R1'):
                    continue
                chosen={}
                for idea in CONTROLS:
                    reason,row=sample(key,signal,idea,scope)
                    flows[idea][reason]+=1
                    if row is not None:
                        chosen[idea]=row
                        parts[idea].append(row)
                for (x,y),out in pairwise.items():
                    if x in chosen and y in chosen and chosen[x].allowed!=chosen[y].allowed:
                        a,b=chosen[x],chosen[y]
                        require(a.layers==b.layers and abs(a.money-b.money)<=2e-12,'paired money')
                        out.append(a)
            for idea,rows in parts.items():
                result[prefix+idea+'_'+part]=dict(flow=dict(flows[idea]),
                                                  **divide(rows,signals,idea))
            for (x,y),rows in pairwise.items():
                result[prefix+x+'_'+y+'_'+part]=dict(base=matched(rows))
    return result

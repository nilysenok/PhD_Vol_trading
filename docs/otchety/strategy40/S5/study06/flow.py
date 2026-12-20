"""Reconstruct the strata and trace every loss from eligible control to matched mass."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
import hashlib
import json
from math import fsum
import pandas as pd
from candidate.agreement import positions,blocked
from r05_adapter import require
from s506.coverage import LABELS,MANDATORY,MONEY,WIDE,matched,folds,memberships
from s506.proof import sample,approved
from s504.prefix import compare
from study06.paths import LEGS,AUX,COV


def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False)


def flat(info):
    supported=info['status']=='SUPPORTED'
    res={k:info[k] for k in ('cells','common','status','weight')}
    for k in ('raw','matched'):
        for i in range(2):
            for field in ('n','dates','tickers'):
                res[f'{k}{i}_{field}']=info[k][i][field]
    deltas=info['deltas']
    require((deltas is None)==(not info['weight'])==(info['values'] is None),'empty effect')
    if not deltas:
        return dict(res,means=None,contrasts=None,prefix=None,within=None,contrast=None,
                    sign=None,fresh=None,exact=None,agreement=None)
    require(len(deltas)==1 and len(info['values'])==2,'group effect')
    values=[tuple(map(Q,side)) for side in info['values']]
    primary=deltas[0]
    q=Q(*map(int,primary['ratios'][0]))
    require(bool(supported)==all(x['dates']>=20 and x['tickers']>=5 for x in info['matched']),
            'support')
    return dict(res,means=encode(info['values']),contrasts=encode(deltas),
                prefix=encode([str(x-y) for x,y,z in values]),
                within=encode([str(y-z) for x,y,z in values]),contrast=float(q),
                sign=primary['signs'][0],fresh=primary['signs'][1],exact=primary['signs'][2],
                agreement=all(d['agreement'] for d in deltas))


DENOM=dict(zip(LABELS,'TA AH GA BY BY TB GB TC TC TC GC AH GA GB BY TB TC TC GC Q'.split()))
FEATURES=LEGS+AUX+COV+['before','net','positive','paid','shift','weekend','skip']


def layout(rows,label,pre,motion,stats):
    cells=defaultdict(lambda:[[],[]])
    raw=Counter()
    common=Counter()
    for r in rows:
        cells[r.cell][r.group].append(r)
        raw[r.p,r.early,r.group]+=1
    out=[]
    for j in (0,1):
        for weighted in (False,True):
            pairs=[]
            for g in cells.values():
                if not g[j]:
                    continue
                count=min(map(len,g))
                if weighted and not count:
                    continue
                for r in g[j]:
                    if weighted:
                        common[r.p,r.early,j]+=1
                    m=motion[pre+DENOM[label],r.day,r.p]
                    require(m['net']==r.money,'unbound campaign')
                    pairs.append((count/len(g[j]) if weighted else 1.,m))
            total=fsum(w for w,_ in pairs)
            require(abs(total-(stats['weight'] if weighted else stats['raw'][j]['n']))<1e-10,
                    'stratum weight')
            values={}
            for k in FEATURES:
                available=[(w,m[k]) for w,m in pairs if m[k] is not None]
                portion=fsum(w for w,v in available)
                values[k+'_mass']=portion
                values[k]=fsum(w*v for w,v in available)/portion if portion else None
            out.append(dict(side=j,weighted=weighted,n=len(pairs),mass=total,**values))
    require(sum(common.values())==sum(x['n'] for x in stats['matched']),'intersection')
    return raw,common,out


def stage(s,k):
    """Diagnose only structural exclusions. Keep clock and fill failures separate."""
    f=s.f
    both=f.gates11&f.gates12
    if k in ('A_H','A_HG'):
        if f.hu<=0:
            return 'H_NOT_HIGHER'
        if k=='A_HG' and not f.can_a:
            return 'GRID'
    if k in ('C_L','C_LG','C_H','C_HG'):
        if (k[2]=='L' and f.lp>=0) or (k[2]=='H' and f.pu>=0):
            return 'P_AT_BOUND'
        if (f.op>=0 if k[2]=='L' else f.op<=0):
            return 'GAP_SIGN'
        if (f.ol==0 if k[2]=='L' else f.ou==0):
            return 'EQUAL_BOUND'
        if k.endswith('G') and not (f.can_l if k[2]=='L' else f.can_h):
            return 'GRID'
    if k=='C_T' and (not f.ol or not f.ou):
        return 'EQUAL_BOUND'
    if k in ('B_T','B_S','B_Q') and not f.recovery:
        return 'NO_RECOVERY'
    if k=='B_F' and f.one>0:
        return 'ALREADY_ABOVE'
    if k=='B_S' and not f.op:
        return 'ZERO_GAP'
    if k=='B_E' and f.six<=0:
        return 'NOT_HELD'
    if k in ('A_Q','B_Q','C_Q','C_J'):
        if k=='C_Q' and f.ten>0:
            return 'ABOVE_10'
        if k=='C_J' and 'GC' not in s.decisions:
            return 'OUTSIDE'
        bit={'A':1,'B':2,'C':4}[k[0]]
        if not (both&(2*bit)):
            return 'PRIOR_LEVEL'
        if f.forced&bit:
            return 'AUTOMATIC'
        if not (f.local_free&bit):
            return 'GRID'
        if k=='C_J' and not f.can_j:
            return 'FIXED_10'
    return ''


def barriers(books,signals,pre):
    by=Counter()
    for (d,p),s in signals.items():
        region=1+(d.year>=2019)
        memberships_now={k:c for k,c,*_ in memberships(s)}
        for label,denom in DENOM.items():
            ident=(p,str(d),False)
            control=books[pre+denom][0]
            if s.f.missing:
                why='INPUT'
            elif ident not in control:
                why='NO_CONTROL'
            else:
                r,t=control[ident]
                structural=stage(s,label)
                require((label in memberships_now)==(not structural),'stage mismatch '+label)
                if t is None:
                    why='CONTROL_'+r.result
                elif structural:
                    why=structural
                elif blocked(books[pre+label[0]][1],p,r.known):
                    why='BUSY'
                else:
                    why='SAMPLE'
                    by[region,label,'zero']+=int(s.f.op==0)
                    if label in ('A_Q','B_Q','C_Q'):
                        bit={'A_Q':1,'B_Q':2,'C_Q':4}[label]
                        by[region,label,'fixed']+=int(bool(s.f.local_fixed&bit))
            by[region,label,why]+=1
    return by


def profiles(signals):
    counts=Counter()
    for (d,p),s in signals.items():
        f=s.f
        if f.missing:
            continue
        r='R1' if d.year<2019 else 'R2'
        facts=dict(opening=(f.ol,f.op,f.ou,f.ow),extension=(f.hu,f.lp,f.pu),
                   recovery=(f.one,f.first,bin(f.crossings).count('1'),f.six),
                   confirm=(f.gates11,f.gates12),passage=(int(bool(f.prior_u)),f.ten,
                        int(bool(f.gates11&8)),int(bool(f.gates12&8))),
                   depth=(f.g,f.d),grid=(f.local_free,f.local_fixed,f.forced),
                   abc=tuple(int(k in s.decisions) for k in 'ABC'))
        for label,value in facts.items():
            counts[r,label,encode(value)]+=1
    return pd.DataFrame([(*k,n) for k,n in sorted(counts.items())],columns=['part','key','value','n'])


def reduce(kept,signals,traces,calendar_rows,motion):
    books={}
    for name,v in kept.items():
        books[name]=(*positions(v),traces[name],v.get('context',v.get('opportunity')))
    require(approved(books)==signals and len(calendar_rows)==sum(not s.f.missing for s in signals.values()),
            'altered permissions')
    for a,b in MONEY+WIDE:
        compare(traces[a].proof,traces[b].proof)
    main,attrition,exclusions,shapes,layers=[],[],[],[],[]
    chain=hashlib.sha256()
    for pre in ('','E_'):
        losses=barriers(books,signals,pre)
        for (reg,label),rows in sample(books,signals,pre).items():
            args=dict(label=label,book=pre+label,part='R'+str(reg),combined=bool(pre),
                      required=label in MANDATORY,sides=2,control=pre+DENOM[label])
            require(losses[reg,label,'SAMPLE']==len(rows),'unexplained loss')
            for (region,key,cause),count in losses.items():
                if region==reg and key==label:
                    layers.append(dict(args,cause=cause,n=count))
            info=matched(label,rows)
            main.append(dict(args,**flat(info)))
            raw,common,out=layout(rows,label,pre,motion,info)
            shapes.extend(dict(args,**a) for a in out)
            attrition.extend(dict(args,ticker=p,early=e,side=j,total=raw[p,e,j],common=common[p,e,j],
                excluded=raw[p,e,j]-common[p,e,j]) for p,e,j in sorted(raw))
            for fold,subset in [('',rows),*folds(rows,reg)]:
                m=matched(label,subset) if fold else info
                chain.update(json.dumps([pre,reg,label,fold,m],sort_keys=True).encode()+b'\n')
                if fold:
                    exclusions.append(dict(args,excluded=fold,**flat(m)))
    require(len(main)==80 and sum(q['required'] for q in main)==44 and len(exclusions)==1640,
            'conditioning table size')
    key=list(main[0])[:7]
    return dict(support=pd.DataFrame(main).assign(evidence=chain.hexdigest()),
                exclusions=pd.DataFrame(exclusions),
                attrition=pd.DataFrame(attrition,columns=key+'ticker early side total common excluded'.split()),
                shapes=pd.DataFrame(shapes),gap=profiles(signals),stages=pd.DataFrame(layers))

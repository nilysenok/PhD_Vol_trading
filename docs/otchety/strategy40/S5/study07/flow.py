"""Reconstruct the strata and trace every loss from eligible control to matched mass."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
import hashlib
import json
from math import fsum
import pandas as pd
from candidate.agreement import positions,blocked
from r05_adapter import require
from s507.coverage import LABELS,MANDATORY,MONEY,WIDE,matched,folds,memberships
from s507.proof import sample,approved
from s504.prefix import compare
from study07.paths import LEGS,AUX,COV


def encode(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False)


def flat(info):
    supported=info['status']=='SUPPORTED'
    res={k:info[k] for k in ('cells','common','status','weight')}
    for k in ('raw','matched'):
        for i in range(2):
            for field in ('n','dates','tickers'):
                res[f'{k}{i}_{field}']=info['groups'][i]['before' if k=='raw' else 'kept'][field]
    deltas=info['deltas']
    require((deltas is None)==(not info['weight'])==(info['values'] is None),'empty effect')
    if not deltas:
        return dict(res,means=None,contrasts=None,prefix=None,within=None,contrast=None,
                    sign=None,fresh=None,exact=None,agreement=None)
    require(len(deltas)==1 and len(info['values'])==2,'group effect')
    values=[tuple(map(Q,side)) for side in info['values']]
    primary=deltas[0]
    q=Q(*map(int,primary['ratios'][0]))
    require(bool(supported)==all(x['dates']>=20 and x['tickers']>=5 for x in (g['kept'] for g in info['groups'])),
            'support')
    return dict(res,means=encode(info['values']),contrasts=encode(deltas),
                prefix=encode([str(x-y) for x,y,z in values]),
                within=encode([str(y-z) for x,y,z in values]),contrast=float(q),
                sign=primary['signs'][0],fresh=primary['signs'][1],exact=primary['signs'][2],
                agreement=all(d['agreement'] for d in deltas))


from s507.proof import PAIRS
from s507.coverage import cell_report,FIELDS,check_folds
from s507.schema import BAN,DAY
from study07.prefixes import profiles
from capital05_money import WEIGHT
from candidate.numbers import near

DENOM=dict(A_J='AJ',A_N='AJ',A_F='AJ',B_T='BY',B_H='B',B_Q='Q',B_I='Q',
           C_Q='Q',C_F='Q',C_L='Q',C_K='Q',**PAIRS)
require(DENOM.keys()==set(LABELS),'basis')
FEATURES=LEGS+AUX+COV+['before','net','positive','paid','shift','weekend','skip','turn']
LEVELS=(*FIELDS,'x')
CELL=['ticker','year','early','j','length','side','n','opposite','mass','weight']
CELL.extend(f'{stage}_{k}' for stage in ('sums','mean','contribution') for k in LEVELS)


def cells(label,rows,info):
    for line in cell_report(label,rows,info):
        values=list(line['cell'])+[line[k] for k in CELL[5:9]]+[str(line['weight'])]
        for field in ('sums','mean','contribution'):
            values.extend(str(line[field][k]) if line[field] else None for k in LEVELS)
        require(len(CELL)==len(values),'cell columns')
        yield dict(zip(CELL,values))


def layout(rows,label,pre,motion,stats):
    blocks=defaultdict(lambda:[[],[]])
    raw=Counter()
    common=Counter()
    for r in rows:
        blocks[r.cell][r.group].append(r)
        raw[r.p,r.early,r.group]+=1
    out=[]
    for j in (0,1):
        book=pre+(label[0] if j and label in PAIRS else DENOM[label])
        by=defaultdict(list)
        for g in blocks.values():
            count=min(map(len,g))
            for r in g[j]:
                m=motion[book,r.day,r.p]
                require(m['net']==r.money and m['j']==r.j,'unbound campaign')
                by['before'].append((Q(1),m))
                by['kept' if count else 'lost'].append((Q(1),m))
                if count:
                    by['weighted'].append((Q(count,len(g[j])),m))
                    common[r.p,r.early,j]+=1
        for stage,summary in stats['groups'][j].items():
            pairs=by[stage]
            total=sum((w for w,_ in pairs),Q())
            require(len(pairs)==summary['n'] and str(total)==summary['mass'],'stratum weight')
            values={}
            for k in FEATURES:
                available=[(w,m[k]) for w,m in pairs if m[k] is not None]
                portion=fsum(w for w,v in available)
                values[k+'_mass']=portion
                values[k]=fsum(float(w)*v for w,v in available)/portion if portion else None
            levels={k:(summary['levels'][k] if total else None) for k in LEVELS}
            if total:
                near(values['net']/WEIGHT,float(Q(levels['money'])))
            out.append(dict(side=j,basis=book,stage=stage,n=len(pairs),mass=float(total),dates=summary['dates'],
                tickers=summary['tickers'],**values,**{'nominal_'+k:v for k,v in levels.items()}))
    require(sum(common.values())==sum(x['kept']['n'] for x in stats['groups']),'intersection')
    return raw,common,out


def barriers(books,signals,pre):
    by=Counter()
    for (d,p),s in signals.items():
        region=1+(d.year>=2019)
        available={k:c for k,c,*_ in memberships(s)}
        ident=p,str(d),False
        for label,denom in DENOM.items():
            current=label[0]
            if s.f.missing&~BAN:
                why='INPUT'
            elif s.f.missing&BAN:
                why='BAN6'
            elif label not in available:
                if label in PAIRS:
                    state=(current in s.decisions,denom in s.decisions)
                    why={ (True,True):'BOTH',(False,False):'NEITHER',
                          (True,False):'LIMIT_LEFT',(False,True):'LIMIT_RIGHT'}[state]
                else:
                    why='NO_CONTROL' if denom not in s.decisions else 'CONDITION'
            else:
                basis=available[label]
                other=denom if label in PAIRS and basis==current else current
                r,t=books[pre+basis][0][ident]
                if not t:
                    why='ORDER_'+r.result
                elif blocked(books[pre+other][1],p,r.known):
                    why='BUSY'
                else:
                    why='SAMPLE'
            by[region,label,why]+=1
    return by


def stages(signals,books):
    rows=[]
    for reg in (1,2):
        subset=[(d,p,s) for (d,p),s in signals.items() if 1+(d.year>=2019)==reg]
        for k in DAY:
            hit=[(d,p,s) for d,p,s in subset if k in s.flags]
            for pre in ('','E_'):
                name=pre+k
                booked=books[name][0]
                data=Counter()
                for d,p,s in hit:
                    if k not in s.decisions:
                        data['ban6']+=1
                        continue
                    order,t=booked[p,str(d),False]
                    if not order.accepted:
                        data['blocked']+=1
                    elif t:
                        data['open' if pd.isna(t.vyhod) else 'sold']+=1
                    else:
                        data[order.result]+=1
                require(sum(data.values())==len(hit),'funnel coverage')
                ready=sum(not s.f.missing&~BAN for d,p,s in subset)
                counts=dict(total=len(subset),ready=ready,price=len(hit),ban6=data['ban6'],
                    rights=len(hit)-data['ban6'],blocked=data['blocked'],
                    submitted=len(hit)-data['ban6']-data['blocked'],ban8=data['BAN'],
                    expired=data['EXPIRED'],pending=data['PENDING'],bought=data['sold']+data['open'],
                    sold=data['sold'],censored=data['open'])
                require(counts['submitted']==counts['bought']+counts['ban8']+counts['expired']+
                        counts['pending'],'order outcomes')
                rows.append(dict(part='R'+str(reg),book=name,**counts))
    return pd.DataFrame(rows)


def reduce(books,signals,motion):
    for a,b in MONEY+WIDE:
        compare(books[a][2].proof,books[b][2].proof)
    main,attrition,exclusions,shapes,layers=[],[],[],[],[]
    tab,full=[],[]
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
            tab.extend(dict(args,**v) for v in cells(label,rows,info))
            raw,common,out=layout(rows,label,pre,motion,info)
            shapes.extend(dict(args,**a) for a in out)
            attrition.extend(dict(args,ticker=p,early=e,side=j,total=raw[p,e,j],common=common[p,e,j],
                excluded=raw[p,e,j]-common[p,e,j]) for p,e,j in sorted(raw))
            reduced=matched(label,[r for r in rows if r.complete])
            full.append(dict(args,**flat(reduced)))
            others={k:matched(label,v) for k,v in folds(rows,reg)}
            check_folds(info,others,reg)
            for fold,m in [('',info),('complete',reduced),*others.items()]:
                chain.update(json.dumps([pre,reg,label,fold,m],sort_keys=True).encode()+b'\n')
                if fold and fold!='complete':
                    exclusions.append(dict(args,excluded=fold,**flat(m)))
    require(len(main)==len(full)==80 and sum(q['required'] for q in main)==56
            and len(exclusions)==1640 and len(shapes)==640,'conditioning table size')
    key=list(main[0])[:7]
    return dict(support=pd.DataFrame(main).assign(evidence=chain.hexdigest()),
                exclusions=pd.DataFrame(exclusions),complete=pd.DataFrame(full),
                cells=pd.DataFrame(tab,columns=key+CELL),
                attrition=pd.DataFrame(attrition,columns=key+'ticker early side total common excluded'.split()),
                shapes=pd.DataFrame(shapes),gap=profiles(signals),stages=pd.DataFrame(layers),
                funnel=stages(signals,books))

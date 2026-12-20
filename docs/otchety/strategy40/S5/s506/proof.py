"""Audit signed synthetic campaign evidence, closed-time controls and support after fills."""
import hashlib
import json
import pandas as pd

from candidate.agreement import positions,blocked
from conditional.schedule05 import address
from r05_adapter import PAPERS,require
from s502.coverage import common_fill
from s504.prefix import compare
from s504.settle import postings
from s506.artificial import cases,EXPECTED
from s506.engine import recover
from s506.schema import DAY
from s506.coverage import Case,LABELS,MANDATORY,memberships,matched,MONEY,WIDE,folds


def add(result,name,tables):
    trace=postings(tables['positions'],tables['trades'])
    orders,busy=positions(tables)
    result[name]=orders,busy,trace,tables.get('context',tables.get('opportunity'))


def approved(books):
    ref,_,_,frame=books['E_REF']
    signals=recover(frame,{k:books[k][3] for k in DAY})
    require(all(k[2] for k in ref),'evening ID')
    for k in DAY:
        orders=books[k][0]
        both=books['E_'+k][0]
        require({(p,str(d),False) for (d,p),s in signals.items() if k in s.decisions}
                ==orders.keys() and set(ref)|set(orders)==both.keys(),'order keys')
        for key,(row,t) in both.items():
            prior=(ref if row.night else orders)[key][0]
            require((prior.known,prior.target,prior.expires,prior.due)==
                    (row.known,row.target,row.expires,row.due),'changed order')
    return signals


def sample(books,signals,pre):
    rows={(part,label):[] for part in (1,2) for label in LABELS}
    for (d,p),s in signals.items():
        if not s.decisions:
            continue
        key=p,str(d),False
        for label,denom,g,depth,yes in memberships(s):
            chosen,busy,actual,_=books[pre+label[0]]
            controls,_,trace,_=books[pre+denom]
            order,trade=controls[key]
            require(order.known==address(d,13) and order.target==address(d,14)
                    and order.due==address(d,45) and (key in chosen)==bool(yes),'stratum keys')
            if trade is None or blocked(busy,p,order.known):
                continue
            k=p,trade.vhod
            proof=trace.proof[k]
            if yes:
                common_fill(chosen[key],controls[key],order.known)
                compare({k:proof},{k:actual.proof[k]},True)
            rows[1+(d.year>=2019),label].append(Case(d,p,s.f.early,g,depth,yes,
                                                     proof.result,trace.local[k],proof.exact))
    return rows


def check_matrix(signals,books):
    schedule={(d,p):(i+j)%17 for d,j in cases() for i,p in enumerate(PAPERS)}
    ready={(d,p) for (d,p),s in signals.items() if not s.f.missing}
    require(ready==set(schedule),'barrier')
    for (d,p),i in schedule.items():
        actual=signals[d,p].decisions
        require(''.join(str(int(k in actual)) for k in 'ABC')==EXPECTED[i],'matrix pattern')
        for k in actual:
            for pre in ('','E_'):
                q,t=books[pre+k][0][p,str(d),False]
                require(t and t.vhod==address(d,14) and t.vyhod==address(d,45)
                        and t.cena_vhoda==t.cena_vyhoda==100.625,'matrix execution')


def verify(books,mode):
    signals=approved(books)
    result={'primary':len(MONEY),'extra':len(WIDE),'count':0,'supported':0,'core':0,'empty':0,
            'omissions':0,'enough':0,'minimum_dates':None,'minimum_papers':None,'zeros':0,
            'sign_changes':0}
    if mode=='matrix':
        check_matrix(signals,books)
    for a,b in MONEY+WIDE:
        compare(books[a][2].proof,books[b][2].proof)
    chain=hashlib.sha256()
    for pre in ('','E_'):
        for (part,label),obs in sample(books,signals,pre).items():
            for fold,subset in [('',obs),*folds(obs,part)]:
                m=matched(label,subset)
                chain.update(json.dumps([pre,part,label,fold,m],sort_keys=True).encode()+b'\n')
                ok=m['status']=='SUPPORTED'
                if fold:
                    result['omissions']+=1
                    result['enough']+=int(ok)
                else:
                    result['count']+=1
                    result['supported']+=int(ok)
                    result['core']+=int(ok and label in MANDATORY)
                    result['empty']+=int(not m['weight'])
                if m['weight']:
                    for field,k in (('minimum_dates','dates'),('minimum_papers','tickers')):
                        result[field]=min([x[k] for x in m['matched']]+[result[field] or 10**6])
                    a,b,c=m['deltas'][0]['signs']
                    result['zeros']+=int(c==0)
                    result['sign_changes']+=int(a!=b or b!=c)
                    if mode=='matrix':
                        require(b==c==0,'postings should be identical')
                else:
                    require(m['deltas'] is None,'unknown as zero')
    require(result['count']==80 and result['omissions']==1640,'coverage')
    if mode=='matrix':
        require(result['supported']==80 and result['core']==44 and result['enough']==1640 and
                result['minimum_dates']>=68 and result['minimum_papers']>=16,'matrix support')
    if mode=='cash':
        require(result['empty']==80,'unexpected cash support')
    result['evidence']=chain.hexdigest()
    return result

"""Reconcile signed synthetic campaigns, notional amounts and balanced keys after executions."""
from collections import Counter
import hashlib
import json

from candidate.agreement import positions,blocked
from conditional.schedule05 import address
from r05_adapter import PAPERS,require
from s502.coverage import common_fill
from s504.prefix import compare
from s504.settle import postings
from s507.artificial import cases
from s507.examples import assignment
from s507.codec import recover
from s507.schema import DAY
from s507.coverage import Case,LABELS,MANDATORY,memberships,matched,MONEY,WIDE,folds,check_folds,cell_report,decompose
from s507.funding import summary
from s507.account import accounts

COUNTS=(180,48,24,156,84,60,72,12,42,144,12,168)
PAIRS=dict(A_Q='Q',A_H='Q',A_L='Q',A_R='AR',A_2='A2',B_R='BR',B_2='B2',C_R='CR',C_2='C2')


def add(result,name,tables):
    trace=postings(tables['positions'],tables['trades'])
    orders,busy=positions(tables)
    cash=summary(tables['requests'],tables['trades'],tables['cash'])
    amount=accounts(tables)
    result[name]=(orders,busy,trace,tables.get('context',tables.get('opportunity')),cash,amount)


def approved(books):
    ref=books['E_REF'][0]
    signals=recover(books['E_REF'][3],{k:books[k][3] for k in DAY})
    require(all(k[2] for k in ref),'evening ID')
    for k in DAY:
        orders=books[k][0]
        both=books['E_'+k][0]
        require({(p,str(d),False) for (d,p),s in signals.items() if k in s.decisions}
                ==orders.keys() and set(ref)|set(orders)==both.keys(),'order keys')
        for key,(row,t) in both.items():
            prior,u=(ref if row.night else orders)[key]
            require((prior.known,prior.target,prior.expires,prior.due,prior.result)==
                    (row.known,row.target,row.expires,row.due,row.result) and
                    (u is None)==(t is None),'joint order')
            if t is not None:
                common_fill((prior,u),(row,t),row.known)
        base={**books[k][2].proof,**books['E_REF'][2].proof}
        require(len(base)==len(books[k][2].proof)+len(books['E_REF'][2].proof),'simultaneous entry')
        compare(base,books['E_'+k][2].proof,True)
    return signals


def sample(books,signals,pre):
    rows={(part,label):[] for part in (1,2) for label in LABELS}
    for (d,p),s in signals.items():
        key=p,str(d),False
        for label,denom,j,length,side in memberships(s):
            center=label[0]
            other=PAIRS.get(label)
            if other:
                require((center in s.decisions)==bool(side) and
                        (other in s.decisions)!=bool(side),'exclusive groups')
                alt=other if side else center
            else:
                alt=center
            controls,_,trace,_,_,amounts=books[pre+denom]
            order,trade=controls[key]
            require(order.known==address(d,7) and order.target==address(d,8)
                    and order.due==address(d,45),'stratum keys')
            if trade is None or blocked(books[pre+alt][1],p,order.known):
                continue
            k=p,trade.vhod
            proof=trace.proof[k]
            if alt in s.decisions:
                chosen=books[pre+alt]
                common_fill(chosen[0][key],controls[key],order.known)
                compare({k:proof},{k:chosen[2].proof[k]},True)
            cost=amounts[k]
            rows[1+(d.year>=2019),label].append(Case(d,p,s.f.early,j,length,side,s.f.complete,
                proof.result,trace.local[k],proof.exact,cost.gross,cost.fee,cost.rf))
    return rows


def expected(n,second):
    # TRIAL07. The rolling month includes the earlier Wednesday for the second probe.
    rows=('A AJ','Q C BY AR A2 C2','A AJ','Q C AJ AR CR A2 C2','Q C AJ AR CR A2 C2',
          'Q C AJ AR A2 C2','Q B C BY A2 C2','Q C BY BR A2 B2 C2','Q B C BY A2 C2',
          'Q C A2 C2','Q C BY A2 C2','Q C A2 C2','Q C','Q CR C2','Q A C AJ AR CR A2 C2',
          'Q A AJ AR CR A2 C2','Q C CR C2')
    return tuple(k for k in rows[n-1].split() if not (second and n!=14 and k=='CR'))


def check_matrix(signals,books):
    keys={(d,p):(assignment(d.year,d.month,i),j) for d,j in cases() for i,p in enumerate(PAPERS)}
    active={(d,p) for (d,p),s in signals.items() if s.decisions}
    require(len(keys)==1428 and active==set(keys),'matrix signals')
    totals=Counter()
    for d,p in keys:
        signal=signals[d,p]
        require(signal.f.complete and not signal.f.missing and not signal.f.early and
                [len(w.dates) for w in signal.f.windows]==[5,20,5,20],'windows')
        require(signal.decisions==expected(*keys[d,p]),'matrix permissions')
        totals.update((d.year,k) for k in signal.decisions)
        for k in signal.decisions:
            for pre in ('','E_'):
                q,t=books[pre+k][0][p,str(d),False]
                require(t and t.vhod==address(d,8) and t.vyhod==address(d,45)
                        and t.cena_vhoda==t.cena_vyhoda==97.,'matrix execution')
    require(all(tuple(totals[y,k] for k in DAY)==COUNTS for y in range(2015,2022)) and
            not books['E_REF'][2].proof,'matrix counts')


def verify(books,mode):
    signals=approved(books)
    result={'primary':len(MONEY),'extra':len(WIDE),'count':0,'supported':0,'core':0,'empty':0,
            'omissions':0,'enough':0,'minimum_dates':None,'minimum_papers':None,'zeros':0,
            'sign_changes':0,'complete':0,'cash':{k:v[4] for k,v in books.items()}}
    if mode=='matrix':
        check_matrix(signals,books)
    money={k:{i:(v.gross,v.fee,v.rf) for i,v in b[5].items()} for k,b in books.items()}
    for a,b in MONEY+WIDE:
        compare(books[a][2].proof,books[b][2].proof)
        change=decompose(money[a],money[b])
        require(change['changed']['gross']==change['changed']['fee']==0,'changed common terms')
        if (a.removeprefix('E_'),b.removeprefix('E_')) in [('A','AJ'),('B','BY'),('C','Q')]:
            require(change['delta']['net']==-change['lost']['net'],'skipped trades')
    for pre in ('','E_'):
        for a,b in [('A','AJ'),('B','BY'),('C','Q')]:
            left,right=books[pre+a],books[pre+b]
            require(left[0].keys()<=right[0].keys() and left[2].proof.keys()<=right[2].proof.keys(),
                    'conditional execution')
    chain=hashlib.sha256()
    for pre in ('','E_'):
        for (part,label),obs in sample(books,signals,pre).items():
            full=matched(label,obs)
            cell_report(label,obs,full)
            reduced=matched(label,[r for r in obs if r.complete])
            others={k:matched(label,v) for k,v in folds(obs,part)}
            check_folds(full,others,part)
            if mode=='matrix':
                require(reduced==full,'missing historical keys on artificial panel')
            for fold,m in [('',full),('complete',reduced),*others.items()]:
                chain.update(json.dumps([pre,part,label,fold,m],sort_keys=True).encode()+b'\n')
                ok=m['status']=='SUPPORTED'
                if fold=='complete':
                    result['complete']+=int(ok)
                    continue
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
                        result[field]=min([x['kept'][k] for x in m['groups']]+[result[field] or 10**6])
                    a,b,c=m['deltas'][0]['signs']
                    result['zeros']+=int(c==0)
                    result['sign_changes']+=int(a!=b or b!=c)
                    if mode=='matrix':
                        require(b==c==0,'postings should be identical')
                else:
                    require(m['deltas'] is None,'unknown as zero')
    require(result['count']==80 and result['omissions']==1640,'coverage')
    if mode=='matrix':
        require(result['supported']==result['complete']==80 and result['core']==56 and
                result['enough']==1640 and result['minimum_dates']==24 and
                result['minimum_papers']==10,'matrix support')
    if mode=='cash':
        require(result['empty']==80,'unexpected cash support')
    result['evidence']=chain.hexdigest()
    return result

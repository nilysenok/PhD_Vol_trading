"""Check both r368 attempts and the two owner snapshots using only archived results."""
import ast
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import reconstruct
from audit_reversal import HERE, S2, DATA, registry, trace, signed, require

RULES=['47e625bcbf7a57cd0d1b13f994f76b8a55b9141addbd0fd5c1a1fc79bc003c85',
       'c66f5da422ec789b5dd40500a484a6e3b2ccb856c12c432dd38c23edb3e5fef1']


def literal(source,name):
    node,=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and
           any(isinstance(v,ast.Name) and v.id==name for v in n.targets)]
    return ast.literal_eval(node.value)


def sectors(names,groups):
    require(len(names)==len(set(names))==17 and len(groups)==4,'universe')
    masks=np.zeros(17,np.int64)
    for group in groups:
        ids=[names.index(i) for i in group.split()]
        require(len(set(ids))==len(ids)>1 and not masks[ids].any(),'overlap')
        for i in ids:
            masks[i]=sum(1<<j for j in ids if j!=i)
    return masks


def snapshot(start,end,stocks,observed):
    # A trade at this exact opening has yet to execute, on either side.
    require(np.all(end>start) and np.all((0<=stocks)&(stocks<17)),'positions')
    result=np.zeros_like(observed,dtype=np.int64)
    for j in np.unique(stocks):
        bought=np.sort(start[stocks==j])
        sold=np.sort(end[stocks==j])
        require(np.all(bought[1:]>sold[:-1]),'overlap')
        result+=(np.searchsorted(bought,observed)-np.searchsorted(sold,observed))<<int(j)
    return result


def chronology(k,b,signal,entry,delay,others):
    d,j=np.where(signal)
    base=54*d
    h=base+entry[d,j]
    require(np.array_equal(d,b['day']) and np.array_equal(j,b['j']) and
            np.array_equal(h+delay,base+b['buy']),'schedule')
    yes=b['q']>0
    start=(base+b['buy'])[yes]
    end=(base+b['sell'])[yes]
    owners=snapshot(start,end,j[yes],h)
    require(np.array_equal(b['occupied'],owners),'owners at placement')
    _,inverse,count=np.unique(h,return_inverse=True,return_counts=True)
    require(np.array_equal(count[inverse],b['cohort']),'simultaneous orders')
    reduced=(k=='C')&((owners&others[j])!=0)
    require(np.array_equal(b['effective'],np.where(reduced,.5,1.)),'sector limit')
    review=base[yes]+224
    require(np.array_equal(b['review_at'][yes],review) and np.all(b['review_at'][~yes]==-1)
            and np.array_equal(b['owners'][yes],snapshot(start,end,j[yes],review)),'morning owners')
    return dict(orders=len(d),filled=int(yes.sum()),reduced=int(reduced.sum()),
                simultaneous=int((b['cohort']>1).sum()),sale_at_review=int(np.isin(review,end).sum()))


def effect(k,b,control):
    require(all(np.array_equal(b[f],control[f]) for f in ('day','j','buy')),'control')
    enhanced=b['cohort']>1 if k=='A' else b['effective']==.5
    delta=b['net']-control['net']
    qty=b['q']!=control['q']
    joint=(b['q']>0)&(control['q']>0)
    require(all(np.array_equal(b[f][joint],control[f][joint]) for f in ('o','sell','x')),
            'common prices and times')
    require(np.all(delta[~qty]==0),'quantity contribution')
    return {name:dict(orders=int(part.sum()),changes=int((part&qty).sum()),
                      fills_changed=int((part&((b['q']>0)!=(control['q']>0))).sum()),
                      cents=int(delta[part].sum()))
            for name,part in [('rule',enhanced),('other',~enhanced)]}


def audit(log):
    (_,row,journal,folder),=[r for r in registry(368) if r[0]==368]
    a,error,b,end=[r for r in journal if r['id'] in ('r368a','r368b')]
    require([a['state'],error['state'],b['state'],end['state']]==['START','ERROR','START','COMPLETE']
            and [a['id'],error['id'],b['id'],end['id']]==['r368a']*2+['r368b']*2
            and 'list' in error['error'] and a['inputs']==b['inputs'],'attempts')
    x,y=a['code'],b['code']
    require(set(x)==set(y) and {k for k in x if x[k]!=y[k]}=={'rules368.py','test_crowd.py'}
            and [x['rules368.py'],y['rules368.py']]==RULES,'changed sources')
    names=literal(signed(S2/'gap58.py',y['../gap58.py']),'NAMES')
    groups=literal(signed(S2/'rules81.py',y['../rules81.py']),'SECTORS')
    others=sectors(names,groups)
    root,pins=trace(row,journal,folder)
    require(root.name=='r368b' and pins==end['output'],'output')
    files=[s+'.npz' for s in ['signals',*SCENARIOS]]
    require(set(files)=={r for r in pins if r.endswith('.npz')},'twelve arrays')
    log('SOURCE',error=error['error'],attempts=RULES,run=root.name,pins=pins,report=row['report_sha256'])
    for f in files:
        require(signed(DATA/'r368a'/f,pins[f])==signed(root/f,pins[f]),'attempt mismatch')
    log('SAME',count=len(files))
    reviews=json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
    def read(name):
        return np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False)
    keys='ABCTUX'
    with read('signals.npz') as data:
        days=data['days'].astype('datetime64[D]')
        fields={k:(data[k+'signal'],data[k+'entry'].astype(int)) for k in keys}
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
            and str(days[-1])=='2021-12-30','days')
    for mode in SCENARIOS:
        delay=int(mode in ('joint','late'))
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        order={}
        with read(mode+'.npz') as data:
            books={k:data[k] for k in keys}
        for k,r in books.items():
            order[k]=chronology(k,r,*fields[k],delay,others)
            cash,_,_=reconstruct(r,bp,days)
            reported=reviews[mode]['arms'][k]
            require(int(cash.sum())==round(reported['net']*100),'cash')
            order[k].update(cents=int(cash.sum()),over=reported['over_buy']+reported['over_sell'])
        pairs={k:effect(k,books[k],books['U']) for k in 'AC'}
        for k,p in pairs.items():
            require(sum(r['cents'] for r in p.values())==order[k]['cents']-order['U']['cents'],'net')
            require(sum(r['changes'] for r in p.values())==
                    sum(reviews[mode]['extra'][k]['amount_changes']),'volume')
        log('MATCH',mode=mode,orders=order,effects=pairs)
    log('PASS',books=len(keys)*len(SCENARIOS))


def run(name):
    require(re.fullmatch('crowd368_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S2 r368 identity, chronological holdings and quantity effects',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_crowd368.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])

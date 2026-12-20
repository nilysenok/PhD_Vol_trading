"""One independent check of 30 aggregate CSVs pinned to a single Git tree."""
from decimal import Decimal as D
from datetime import datetime,timezone
import json
import os
import subprocess
import sys
from peer605.sample import HERE,read,digest,require,PINS,BOOKS,keys,decode,ORDER
from peer605.matching import matched,Checks,key,PARTS,BASE,groups,NAMES
from peer605.finance import risk
from peer605.finance02 import money,grid
from peer605.verify03 import compares
from peer605.pair_diag import check_pairs

REV='98d87d9d33f22729eb5677fd45d10c63a03e8e9f'
REPORT='8dc7bf12979bcfca3829e6db2b285bc22be2c6f600f699315683f9b394d94cee'
METHODS={k:PINS[k] for k in ('CHECK02.md','UNITS.md')}
TRAIL={'verify01.jsonl':'d9b695a56cf1684ccb809bcaa5c0d146fc2ef5140b74d406bb15e6d125c0d450',
       'verify02.jsonl':'a5d573fe406c66339ff82ed1588c56573da5bed9ecfc26fe96f599c865335e36',
       'pair_diag01.jsonl':'2b3d3dd67eef7b5019ac56bcb58985d5950a7b72c24e8bd1ea47ee16269efda5',
       'verify03.jsonl':'58fe6ed85578f9c4a633f16d4d4f08b68473f6fa98b4faa1d8b8fa8970f28123'}
MODULES=('sample.py verify03.py pair_diag.py matching.py ratios.py finance.py finance02.py '
         'public.py test_public_s605.py').split()


def blob(rev,name,expected):
    require((name in METHODS and (rev,expected)==METHODS[name]) or
            (rev==REV and ((name=='summary01.jsonl' and expected==REPORT) or
                           name in {'tables/'+k+'.csv' for k in BOOKS})),'unapproved name')
    raw=subprocess.check_output(['git','show',rev+':docs/otchety/strategy40/S6/study05/'+name],cwd=HERE)
    require(digest(raw)==expected,'Git hash '+name)
    return raw


def sources(emit):
    for k,pin in TRAIL.items():
        raw=read(HERE/k)
        require(digest(raw)==pin,'prior attempt '+k)
        data=[json.loads(line) for line in raw.splitlines()]
        require(data[0]['event']=='START' and all(v['calls']==0 for v in data) and
                data[-1]['event']==('ERROR' if k in ('verify01.jsonl','verify02.jsonl') else 'SUCCESS'),
                'prior terminal '+k)
    for k,(rev,sha) in METHODS.items():
        blob(rev,k,sha)
    head,end=map(json.loads,blob(REV,'summary01.jsonl',REPORT).splitlines())
    require(head['event']=='START' and end['event']=='SUCCESS' and head['calls']==end['calls']==0,'scope')
    files=end['files']
    require(set(files)==set(BOOKS) and len(files)==30 and
            sum(x['rows'] for x in files.values())==51186,'receipt')
    data={k:blob(REV,'tables/'+k+'.csv',v['sha']) for k,v in files.items()}
    emit('SEALED',files=files,rows=51186)
    out={k:decode(b,dict(files[k],bytes=len(b))) for k,b in data.items()}
    keys(out)
    return out


def integer(text):
    v=D(text)
    require(v.is_finite() and v==v.to_integral_value(),'non-integer count')
    return str(int(v))


def types(t):
    # CSVs with blank entries may render exact integer counts with a decimal point.
    columns=dict(support='dates tickers keys',sensitivity='weight cells left_buys right_buys left_dates '
                 'right_dates left_papers right_papers original_sign fresh_sign exact_sign',
                 matched='weight',orientation='buys papers dates',trades='n',duration='n',
                 P='n i j loss',V='a b out_a out_b both',loss_counts='n dates',state='n allowed selected filled',
                 ticker_year='i',ticker_quarter='i',S='i',C='i')
    for section,names in columns.items():
        for r in t[section]:
            for k in names.split():
                if r[k]:
                    r[k]=integer(r[k])
    for q in t['sensitivity']:
        require(bool(int(q['cells']))==bool(int(q['weight'])),'empty strata')
        if not int(q['weight']):
            require(not any(q[k] for k in ('prefix','within','stable')),'empty signs')


def summary(t,days,rank):
    support=t['support']
    flags=groups()
    centers={}
    for c in BASE:
        req=[q for q in support if q['center']==c and
             (q['center'],q['control'],q['part'],q['group']) in flags]
        weak=[[q[k] for k in ('control','part','group','keys','dates','tickers')]
              for q in req if q['status']!='PASS']
        totals={}
        for p in PARTS:
            row=days[c,'part',p]
            v=[q for q in t['pairs'] if q['a']==c and q['b'] in BASE[c] and q['part']==p]
            require(len(v)==len(BASE[c]),'pair count')
            totals[p]=dict(buys=row['buy'],positive=[D(row[k])>0 for k in ('net','xs')],
                fails={m:[q['b'] for q in v if q['pass_'+m]!='PASS'] for m in ['X','K']},
                ref=[next(q['delta_'+k] for q in v if q['b']=='REF') for k in ('net','X','K')])
        centers[c]=dict(needed=len(req),insufficient=weak,parts=totals)
    orientation=[]
    for a,b,p in ORDER:
        for side in ('left','right'):
            data=[r for r in t['orientation'] if key(r)==(a,b,p) and r['side']==side]
            values=[]
            for stage in ('before','kept','lost','weighted'):
                z={r['orientation']:r for r in data if r['stage']==stage}
                values.append([z['all'][k] for k in ('buys','dates','papers','bp')]+
                              [z[v]['buys'] for v in ('plus','minus','other')])
            orientation.append([a,b,p,side,values])
    cash=[]
    for p in NAMES:
        stock=days[p,'all','R']
        cash.append([p,stock['buy'],*[str(D(stock[k])*100/17) for k in ('fee','net','rf','xs')],
                     str(D(rank[p,'5']['k'])*100/17)])
    raw=[[v[k] for k in ('control','part','group','keys','dates','tickers','status')]
         for v in support if v['center']=='A']
    return dict(centers=centers,orientation=orientation,cash=cash,coverage_A=raw)


def verify(t,emit):
    types(t)
    check=Checks()
    statuses=check_pairs(t['pairs'])
    require(not statuses['disagreements'] and D(statuses['worst'])<=D('2e-12'),'unresolved signs')
    result=matched(t,check)
    result['statuses']=statuses
    result['calendar']=grid(t,check.close,28)
    emit('MATCHED',**result)
    days,rank=money(t,check)
    votes=compares(t,days,rank,check)
    risk(t,days,check)
    emit('VERIFIED',votes=votes,checks=check.n,maximum=str(check.worst),**summary(t,days,rank))
    return dict(checks=check.n,maximum=str(check.worst),power=result['power'],signs=result['signs'],votes=votes)


def run(number):
    require(number=='01','number')
    log=HERE/'result01.jsonl'
    def pins():
        return {k:digest(read(HERE/k)) for k in MODULES}
    fixed=pins()
    with log.open('x') as out:
        def emit(event,**fields):
            row=dict(utc=datetime.now(timezone.utc).isoformat(),calls=0,event=event,**fields)
            out.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
            out.flush()
            os.fsync(out.fileno())
        emit('START',code=fixed,prior=TRAIL,methods=METHODS,revision=REV,receipt=REPORT,
             s5=9691,s6=11235,N=20926)
        try:
            t=sources(emit)
            result=verify(t,emit)
            require(pins()==fixed,'code drift')
        except BaseException as e:
            emit('ERROR',reason=repr(e)[:500])
            raise
        emit('SUCCESS',**result)
    print(result,digest(read(log)))


if __name__=='__main__':
    run(*sys.argv[1:])

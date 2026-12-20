"""Audit only the signed S5-06 summaries. Decompose changes on actually purchased paths."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum
import os
import re
import sys

from audit_s506_release import (FILES,FIELDS,FOLDER,HOME,HERE,adjustment,demand,lines,
                                read,report,signature,table)

RECEIPT='f8685f5ecf8946270e1685211fc70c88d5f53dd54cbc14baeb8df53e96a05d0a'
GRANT='1ffcce8c10c1712d53c3dfeda22376d11d895b665c3d532aa171d19424efa743'
STUDY='4af495d6b00f8c947f32b88fd9d21d3b0414ea2573fa1c33ec41bc2e4499d183'
COUNT='539d77f1667ad8106d43af9d34198725fb844ffce8153231df0b9b30b8b01bd3'
UNIT=float(Fraction(2000,2001))
LEGS='closing gap pre_open first hour wait_break confirm queue holding'.split()


def load():
    stem=HOME/'published506_R_01'
    s,e=lines(read(stem.with_suffix('.jsonl'),RECEIPT))
    scope,=lines(read(HOME/'release01.json',GRANT))
    demand(s['event']=='START' and s['scope']==scope and s['release']==GRANT
           and e['event']=='SUCCESS' and e['graph']=='AGREE' and e['edge_changes']==e['coordinates']==0
           and s['calls']==e['calls']==0 and signature(s['code'])==scope['method'],'approval')
    demand(scope['N']==20978 and scope['count']==COUNT and scope['audit']==STUDY,'count')
    sources=lines(read(FOLDER/'study506_R_01.jsonl',STUDY))
    first,=[r for r in sources if r['event']=='PUBLISHED' and r['role']=='author']
    demand(sources[-1]['event']=='SUCCESS' and set(e['files'])==FIELDS,'publication')
    data={}
    for k,item in e['files'].items():
        data[k],_=table(stem,k,item)
        if k in FILES:
            demand(len(data[k])==first['files'][k]['rows'],'export')
    demand(sum(map(len,data.values()))==23531,'total')
    adjustment(dict(maxT=data['maxT'],search=data['adjustment']),20978)
    view=dict(data,adjustment=[dict(r,N=None,search=None,binary=None) for r in data['adjustment']],
              maxT=[dict(r,attempts=None,guard=None) for r in data['maxT']])
    report(view,sources[-1])
    return data


def close(x,y):
    demand(abs(x-y)<=2e-12,'component sum')


def decompose(paths,payments):
    count=sum(r['n'] for r in paths)
    demand(count==sum(r['n'] for r in payments)>0,'day purchases')
    result={'n':count}
    for r in paths:
        demand(all(r[k+'_n']==r['n'] for k in LEGS[:-1]+['before','net']),'missing leg')
        close(r['before_sum'],fsum(r[k+'_sum'] for k in LEGS[1:-1]))
        demand(r['holding_n']==r['n']*(r['sale']!='RIGHT_EDGE'),'censoring')
    for k in LEGS+['before','net']:
        result[k]=fsum(r[k+'_sum'] or 0 for r in paths)
    result['censored']=count-sum(r['holding_n'] for r in paths)
    result['after_open']=fsum(result[k] for k in LEGS[2:-1])
    result['fee']=17*fsum(r['fee'] for r in payments)
    result['gross']=17*fsum(r['gross'] for r in payments)
    close(result['fee'],(2*count-result['censored'])*UNIT/2000)
    close(result['net'],17*fsum(r['net'] for r in payments))
    close(result['net']+result['fee'],result['gross'])
    close(result['before'],result['gap']+result['after_open'])
    result['bp']={k:result[k]*10000/count for k in ('closing','gap','after_open','before')}
    if not result['censored']:
        result['bp']['holding']=result['holding']*10000/count
    result['bp'].update({k:result[k]*10000/count/UNIT for k in ('net','fee','gross')})
    return result


def audit(log):
    log('INPUT',grant=GRANT,receipt=RECEIPT,study=STUDY,N=20978)
    t=load()
    log('COVERAGE',signs={k:dict(Counter(str(r['sign']) for r in t[k]))
                          for k in ('support','exclusions')})
    purchases=0
    for book,p in sorted({(x['book'],x['part']) for x in t['path']}):
        def rows(k):
            return [x for x in t[k] if (x['book'],x['part'])==(book,p)]
        payments=[x for x in rows('components') if x['kind']=='DAY']
        info=decompose(rows('path'),payments)
        cash=[x for x in rows('reserve') if x['kind']=='DAY']
        demand(sum(x['wanted'] for x in cash)==info['n'],'day reserve')
        info['strict']=sum(x['strict'] for x in cash)
        purchases+=info['n']
        log('PATH',book=book,part=p,**info)
    demand(purchases==sum(x['n'] for x in t['components'] if x['kind']=='DAY'),'all day purchases')
    log('PASS',entries=purchases,files=len(t),rows=sum(map(len,t.values())))


def run(name):
    demand(re.fullmatch('opening506_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S5-06 aggregate path and costs',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_opening506.py','audit_s506_release.py','audit_s504_release.py',
             'audit_s504_totals.py','audit_c131.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])

"""Independently join signed Parquet headers to the S5-06 in-memory estimate."""
from collections import Counter
import re

from audit_s503 import limits as previous
from audit_s506_matrix import (BOOKS, GIB, MATRIX, METHOD, PINS, ROLES, SOURCE,
                               demand, lines, read, signature)

STOP='7dc4fbed8b4370141152a2daed1204ac9e9f9f5702b0da1c6513645e11f9a484'
SCHEMA='017ce2b51281606589084fc2c1c4af2076a167b85e57de7dadcae4e0a88583b2'
FORECAST='7256696720b8906b6223841f51cfd7807f3bf1f55338468b2c747142c5adbfb2'
GENERATOR='061ca8679894134b507fa4b8633977437dfcb46ae1b15cf91442d071af670f16'
EXPECTED={'author':[[74,36],[80,180]],'independent':[[134,0],[380,0]]}
TYPES=dict(ticker='string',storona='string',prichina='string',barov='int64',
           vhod='timestamp[ns]',vyhod='timestamp[ns]')


def limits():
    templates=previous()
    expected={}
    for book in BOOKS:
        ref=book if book in ('E_REF','REF118') else 'E_Q' if book.startswith('E_') else 'Q'
        expected.update({(book,k):size for (b,k),size in templates.items() if b==ref})
    demand(len(expected)==288 and sum(expected.values())==201242944,'bounds')
    return expected


def fields(role,kind,m,p):
    demand(len(m)==len(p)>0 and len(set(x[0] for x in m))==len(m),'column count')
    result=[]
    for x,y in zip(m,p):
        demand(len(x)==len(y)==8 and x[0]==y[0] and x[2] is y[2] and type(x[2]) is bool,'field')
        demand(y[1]!='null' and y[4]!='Null','untyped')
        if x!=y:
            if x[1]=='double':
                demand(role=='author' and kind in ('trades','best5_selected','best5_ranking')
                       and TYPES.get(x[0])==y[1] and x[3:5]==['DOUBLE','None'],'double')
            else:
                demand(x[1]=='null' and x[3:5]==['INT32','Null'],'null')
            result.append([x[0],x[1],y[1]])
    return result


def compare(role,header,desc,measured):
    expected=limits()
    items=measured['items']
    demand(header['role']==measured['role']==desc['role']==role and
           len(desc['specs'])==len(desc['bindings'])==len(items)==288,'roles')
    demand(set(header['matrix'])==set(header['positive'])=={'/'.join(k) for k in expected},'inventory')
    demand({(r['name'],r['kind']):r['rows'] for r in items}==expected and
           desc['rows']==sum(expected.values()),'shape')
    schemas=header['schemas']
    demand(all(signature(cols)==h for h,cols in schemas.items()),'headers')
    counts=[Counter(),Counter()]
    pairs=Counter()
    for spec,binding,r in zip(desc['specs'],desc['bindings'],items):
        name,kind=r['name'],r['kind']
        key=name+'/'+kind
        a,b=(header[k][key] for k in ('matrix','positive'))
        demand(all(t['empty'] is (t['rows']==0) and 0<=t['rows']<=r['rows'] for t in (a,b))
               and (a['rows'] or b['rows']),'empty')
        pairs[a['empty'],b['empty']]+=1
        other,full=(a,b) if a['empty'] else (b,a)
        m,p=(schemas[t['schema']] for t in (other,full))
        changes=fields(role,kind,m,p)
        demand(bool(changes)==other['empty'],'two full schemas')
        counts[int(b['empty'])].update(x[1] for x in changes)
        which='positive_01' if a['empty'] else 'matrix_02'
        demand(binding==[name,kind,a['sha'],a['rows'],b['sha'],b['rows'],which,changes]
               and spec==[name,kind,r['rows'],[f[:3] for f in p]],'binding')
    demand(pairs=={(False,False):211,(True,False):17,(False,True):60} and
           [[x['null'],x['double']] for x in counts]==desc['empty_counts']==EXPECTED[role],'substitutions')
    unit=desc['block']
    demand(unit==4096 and all(item['size']>0 and re.fullmatch('[a-f0-9]{64}',item['sha']) and
           item['charge']==16384+unit*((item['size']+unit-1)//unit) for item in items),'charge')
    return sum(item['charge'] for item in items)+294912+2**24


def estimate():
    error=lines(read(SOURCE/'estimate01.jsonl',STOP))
    headers=lines(read(SOURCE/'schema01.jsonl',SCHEMA))
    log=lines(read(SOURCE/'estimate02.jsonl',FORECAST))
    demand([r['event'] for r in error]==['START','ERROR'] and
           'unequal existing type ticker' in error[-1]['reason'],'stop')
    demand([r['event'] for r in headers]==['START','FOOTERS','FOOTERS','SUCCESS'] and
           [r['event'] for r in log]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
           and not any(r['calls'] for r in error+headers+log),'sequence')
    h=log[0]
    demand(h['sources']==headers[0]['sources']=={'matrix_02':MATRIX,'positive_01':PINS['positive']}
           and h['prior']==headers[0]['prior']==STOP and h['diagnostic']==SCHEMA
           and h['method']==headers[0]['method']==METHOD and h['generator']==GENERATOR,'inputs')
    demand((h['limit'],h['reserve'],h['safety'],h['service'],h['meta'])==
           (GIB,9*GIB,294912,2**24,16384),'scope')
    for paths,root in ((h['code'],SOURCE.parent),(headers[0]['code'],SOURCE)):
        for path,pin in paths.items():
            read(root/path,pin)
    for i,role in enumerate(ROLES):
        desc,measured=log[1+2*i:3+2*i]
        total=compare(role,headers[i+1],desc,measured)
        demand(total==measured['charge']==log[-1]['charges'][i]<GIB,'space')
        print(role,desc['rows'],desc['empty_counts'],total,GIB-total)
    return log


if __name__=='__main__':
    estimate()

"""Identify the stage at which S6-05 A loses sample coverage, using only published counts."""
import csv
from datetime import datetime, timezone
from decimal import Decimal as D
from hashlib import sha256
from io import StringIO
import json
import os
import re
import sys

from audit_c131 import HERE, demand, lines, read

FOLDER=HERE/'S6/study05'
SUMMARY='8dc7bf12979bcfca3829e6db2b285bc22be2c6f600f699315683f9b394d94cee'
PLAN='aa6117fc771e3dee90c42d7ff3ea3c61eec27d5647de9b8f7111648d1b4e368a'
PAIR='a92d08fee148373c4618e2fe8409d57cfe2ae0713bff9fbedf1ca3a5cc6750af'
PARTS=('R1','R2')
TAGS=('signals','support','pairs')
METHODS={'UNITS.md':'c8e9a654024169e76a862b627cd69559219ce69a9448475b9d7b5d9dada8aee1',
         'CHECK02.md':'9a23d786f7091260e06b6bbd4a4c4e5a66ed3f5680bb922dd7aadcf86b4d8be4'}


def source(log):
    start,end=lines(read(FOLDER/'summary01.jsonl',SUMMARY))
    demand(start['event']=='START' and end['event']=='SUCCESS' and start['plan']==PLAN
           and start['pair']==PAIR and start['calls']==end['calls']==0,'receipts')
    demand(len(end['files'])==30 and sum(r['rows'] for r in end['files'].values())==51186,'scope')
    for name,pin in METHODS.items():
        read(FOLDER/name,pin)
    pins={k:end['files'][k] for k in TAGS}
    log('INPUT',pins=pins)
    out={}
    for name,item in pins.items():
        raw=read(FOLDER/'tables'/(name+'.csv'),item['sha'])
        table=csv.DictReader(StringIO(raw.decode()))
        rows=list(table)
        demand(len(rows)==item['rows'] and len(set(table.fieldnames))==len(table.fieldnames)
               and all(None not in row and None not in row.values() for row in rows),name)
        out[name]=rows
    return out


def one(rows,**filters):
    found=[r for r in rows if all(r[k]==v for k,v in filters.items())]
    demand(len(found)==1,'unique '+str(filters))
    return found[0]


def orientation(signal,rights,bought):
    n=int(signal['keys'])
    u,w,j,f,a,b=[int(signal[x]) for x in ('raw_AU','raw_AD','raw_AJ','raw_AF','raw_A','bought_A')]
    demand(n>=f>=a==j>=b>=0,'nested A')
    demand(min(u,w)>=j and n-u-w+j>=0,'AU AD partition')
    result={'ready_side':n,'neither':n-u-w+j,'u_only':u-j,'w_only':w-j,'joint':j,
            'lost_final':n-f,'lost_previous':f-a,'not_bought':a-b,'bought':b}
    for key,row,total in [('rights',rights,a),('buys',bought,b)]:
        keys,dates,names=[int(row[x]) for x in ('keys','dates','tickers')]
        demand(keys==total and 0<=dates<=keys and 0<=names<=min(17,keys) and keys<=dates*names,
               'date or ticker count')
        good=dates>=20 and names>=5
        demand(row['mandatory']=='True' and row['status']==('PASS' if good else 'INSUFFICIENT'),
               'orientation status')
        result[key]=[keys,dates,names]
    demand(result['buys'][1]<=result['rights'][1] and result['buys'][2]<=result['rights'][2],
           'acquisitions outside rights')
    demand(sum(result[k] for k in ('lost_final','lost_previous','not_bought','bought'))==n,'stages')
    return result


def audit(t,log):
    support=t['support']
    mandatory=[r for r in support if r['mandatory']=='True']
    demand(len(mandatory)==200,'mandatory groups')
    gaps=[r for r in mandatory if r['status']!='PASS']
    demand(len(gaps)==4 and {(r['center'],r['control'],r['part'],r['group']) for r in gaps}==
           {('A','orientation',p,g+'_plus') for p in PARTS for g in ('right','buy')},'shortfalls')
    for part in PARTS:
        side=[r for r in t['signals'] if r['field']=='side_A' and r['part']==part]
        demand(len(side)==9 and set(r['key'] for r in side)==set(map(str,range(-4,5))),'side codes')
        demand(all(int(r['raw_A'])==int(r['bought_A'])==0 for r in side if abs(int(r['key']))!=2),
               'nonconflicts')
        for label,sign in [('minus','-2'),('plus','2')]:
            def group(k):
                return one(support,center='A',control='orientation',part=part,group=k+'_'+label)
            data=orientation(one(side,key=sign),group('right'),group('buy'))
            log('SIDE',part=part,side=label,**data)
        controls={}
        for center in 'ABC':
            r=one(t['pairs'],a=center,b='REF',part=part)
            ref={}
            panel={}
            for field in ('net','X','K'):
                base,other,delta=[D(r[k]) for k in (field+'_a',field+'_b','delta_'+field)]
                demand(abs(base-other-delta)<D('1e-10'),'pair arithmetic')
                ref[field]=str(other)
                panel[field]=[str(base),str(delta)]
            demand(not controls or controls['REF']==ref,'common benchmark')
            controls.update(REF=ref)
            controls[center]=panel
        log('BENCHMARK',part=part,amounts=controls)
    log('PASS',supported=len(mandatory)-len(gaps))


def run(name):
    demand(re.fullmatch('conflict605_[0-9]{2}[.]jsonl',name),'output')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S6-05 A support before execution and comparison with REF',
            summary=SUMMARY,methods=METHODS,tags=TAGS,
            code={p:sha256(read(HERE/p)).hexdigest() for p in ('audit_conflict605.py','audit_c131.py')})
        try:
            audit(source(log),log)
        except BaseException as e:
            log('ERROR',error=str(e)[:160])
            raise


if __name__=='__main__':
    run(sys.argv[1])

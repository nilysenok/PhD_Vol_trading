"""Source discrimination only. Inputs restricted to signed, date-bounded CBR metadata."""
from collections import Counter
import json
from decimal import Decimal as D
from datetime import date
from statistics import NormalDist
from math import sqrt
from deposit_check import PIN, PRINTS, read, extract
from cbr_fx import FIRST,LAST,HERE,ROOT,need
from bank_shape import digest,write

PREVIOUS='3107161341c1855343aa4ecdff4e07df5f290951c92683825301bd98f4c823f4'
RANGES={'early':range(2015,2019),'late':range(2019,2022),'all':range(2015,2022)}
M=(1,4524,7471)


def direction(bid,limit):
    need(all(x.is_finite() and x>0 for x in (bid,limit)),'volumes')
    return 'above' if bid>limit+D('.55') else 'below' if bid<limit-D('.55') else 'unresolved'


def size(n,p,m):
    need(n>=0 and p>=0 and m>=1,'counts')
    if not n or not p:
        return None
    normal=NormalDist()
    return round((normal.inv_cdf(.8)-normal.inv_cdf(.05/m))*sqrt(1/n+1/p),6)


def summary(rows):
    counts=Counter(x for x,_,_ in rows)
    rt=Counter((x+'_'+s) for x,s,_ in rows)
    return dict(n=len(rows),limit=counts,rates=rt,mixed=sum(m for _,_,m in rows),
                target={m:size(counts['above'],counts['below'],m) for m in M})


def assess(records):
    freq=Counter(day for day,raw in records)
    prints={date.fromisoformat(t[0]):D(t[3]) for t in (l.split() for l in PRINTS.splitlines())}
    compare=Counter()
    pairs={}
    for day,raw in records:
        r=dict(raw)
        if r['DepoTerm'].strip()!='1W':
            continue
        need(day not in pairs and not r.get('Comment','').strip(),'duplicate or note')
        x,z,c,h=map(D,(r['PredlVolume'],r['MaxVolume'],r['CutRate'],r['MaxRate']))
        need(c.is_finite() and h.is_finite() and 0<c<=h,'rates')
        sign=direction(x,z)
        pairs[day]=(sign,'discount' if c<h else 'equal',freq[day]>1)
        if day in prints:
            compare[sign+'_'+direction(prints[day],z)]+=1
    need(len(pairs)==275 and len(freq)==376 and sum(compare.values())==12,'coverage')
    overall={}
    for tag,years in RANGES.items():
        subset={t:z for t,z in pairs.items() if t.year in years}
        out=summary(list(subset.values()))
        out['omit']={y:summary([z for t,z in subset.items() if t.year!=y]) for y in years}
        overall[tag]=out
    annual={y:summary([z for t,z in pairs.items() if t.year==y]) for y in RANGES['all']}
    return dict(annual=annual,overall=overall,print_check=compare)


def run():
    code={n:digest(read(HERE/n)) for n in ('deposit_check.py','deposit_limit.py',
        'test_deposit_limit.py','DEPOSIT_LIMIT.md','cbr_fx.py','bank_shape.py')}
    with (HERE/'deposit_limit_01.jsonl').open('x') as out:
        write(out,'START',code=code,previous=PREVIOUS,pin=PIN)
        try:
            last=[json.loads(line) for line in read(HERE/'deposit_precision_01.jsonl',PREVIOUS).splitlines()]
            need(last[-1]['event']=='CHECKED' and all(code[k]==last[0]['code'][k]
                 for k in ('deposit_check.py','cbr_fx.py','bank_shape.py')),'prior')
            waves=[json.loads(line) for line in read(HERE/'deposit_01.jsonl',PIN).splitlines()]
            need(waves[3]['file']=='all' and waves[2]['event']=='BYTES' and waves[-1]['event']=='PASS','source')
            xml=read(ROOT/'deposit_01/all.xml',waves[2]['sha'])
            full=extract(xml,FIRST,LAST)
            need(len(full)==431,'length')
            result=assess(full)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,reason=str(e)[:80])
            raise
        write(out,'CHECKED',**result)
        for tag,item in result['overall'].items():
            print(tag,{k:v for k,v in item.items() if k!='omit'})
        print(result['print_check'])


if __name__=='__main__':
    run()

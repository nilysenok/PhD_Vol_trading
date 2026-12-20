"""Frequencies and exact inclusion checks. No target labels and no identification of trading days."""
from collections import Counter
from datetime import date
from decimal import Decimal
from fractions import Fraction
import json
from time import sleep
from urllib.parse import urlencode

from cbr_fx import HERE, ROOT, FIRST, need
from bank_shape import digest, write
from treasury_shape import URL, KEYS, PARTS, PDF, distinct, fetch

END=date(2021,12,28)
TERMS=('3-Year','7-Year')
SHAPE='63585fa5cf5e51f2fbe85ad1437c953ff8c7bdd22ba234061e4ed5cd8ad0d4ce'
REFERENCE={
    ('2018-12-27','9128285T3'):[31988328300,5752350000,4678000000,21557978300],
    ('2019-12-09','912828YW4'):[37843440000,10250500000,9018000000,18574940000],
    ('2021-08-26','91282CCV1'):PDF
}


def query(a,b):
    need(type(a) is date and type(b) is date and FIRST<=a<=b<=END,'dates')
    filters=(f'auction_date:gte:{a},auction_date:lte:{b},announcemt_date:gte:{FIRST},'
             'security_type:eq:Note,security_term:in:(3-Year,7-Year)')
    return URL+'?'+urlencode({'fields':','.join(KEYS),'filter':filters,
                 'sort':'auction_date,cusip','page[size]':500,'format':'json'})


def parts():
    yield 'all',FIRST,END
    for y in range(2015,2022):
        yield str(y),date(y,1,1),min(date(y,12,31),END)


def positive(s):
    v=Decimal(s)
    need(v.is_finite() and v>0,'nonpositive')
    return v


def money(r):
    a=[positive(r[k]) for k in PARTS]
    need(all(x==int(x) for x in a) and sum(a[1:])==a[0],'partition')
    return list(map(int,a))


def parse(raw,a,b):
    query(a,b)
    # No assumption of the shape probe's ten-row bound.
    payload=json.loads(raw,object_pairs_hook=distinct)
    rows=payload['data']
    info=payload['meta']
    need(0<len(rows)==info['total-count']<=500 and info['total-pages']==1,'pagination')
    out={}
    for r in rows:
        need(set(r)==set(KEYS) and r['security_type']=='Note' and r['security_term'] in TERMS,'fields')
        d,e=map(date.fromisoformat,(r['auction_date'],r['announcemt_date']))
        need(FIRST<=e<d and a<=d<=b,'clock')
        k=(d.isoformat(),r['cusip'])
        need(k not in out and len(k[1])==9 and k[1].isalnum(),'key')
        money(r)
        positive(r['offering_amt'])
        positive(r['bid_to_cover_ratio'])
        out[k]=r
    need(sorted(out)==list(out),'order')
    return out


def inspect(group):
    dates={k[0] for k in group}
    seq=sorted(group)
    counters=Counter()
    for col in PARTS[1:]:
        shares=[Fraction(Decimal(group[k][col]))/int(positive(group[k][PARTS[0]])) for k in seq]
        counters[col]=sum(v!=u for v,u in zip(shares,shares[1:]))
    return dict(records=len(group),dates=len(dates),months=len({k[:7] for k in dates}),
                changed=dict(counters),above=sum(money(r)[0]>positive(r['offering_amt']) for r in group.values()),
                flags=dict(Counter(r['reopening']+' / '+r['inflation_index_security'] for r in group.values())))


def verify(full,blocks):
    need(full==blocks and full,'annual')
    for key,amount in REFERENCE.items():
        need(money(full[key])==amount,'PDF')
    known=full['2021-08-26','91282CCV1']
    need(known['announcemt_date']=='2021-08-19' and positive(known['offering_amt'])==62000000000,'offer')
    terms=[{k:v for k,v in full.items() if v['security_term']==term} for term in TERMS]
    overlap=[{k[0][:7] for k in v} for v in terms]
    return dict(checked=12,offer=True,all=inspect(full),by_term={k:inspect(v) for k,v in zip(TERMS,terms)},
                common_months=len(overlap[0]&overlap[1]))


def run():
    base=ROOT/'treasury_01'
    need(not base.exists() and base.resolve()==base,'path')
    with (HERE/'treasury_01.jsonl').open('x') as out:
        names=['treasury_range.py','test_treasury_range.py','TREASURY_RANGE.md','treasury_shape.py',
               'bank_shape.py','cbr_fx.py']
        write(out,'START',code={p:digest((HERE/p).read_bytes()) for p in names},shape=SHAPE)
        try:
            need(digest((HERE/'treasury_shape_01.jsonl').read_bytes())==SHAPE,'shape')
            base.mkdir()
            blocks={}
            for name,a,b in parts():
                url=query(a,b)
                write(out,'QUERY',name=name,url=url)
                raw=fetch(url)
                write(out,'RECEIVED',name=name,sha=digest(raw),size=len(raw))
                group=parse(raw,a,b)
                with (base/(name+'.json')).open('xb') as f:
                    f.write(raw)
                if name=='all':
                    full=group
                else:
                    need(not set(blocks)&set(group),'overlap')
                    blocks.update(group)
                write(out,'CHECKED',name=name,**inspect(group))
                sleep(.4)
            result=verify(full,blocks)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,status=getattr(e,'code',None),reason=str(e)[:160])
            raise
        write(out,'PASS',**result)
        print(result)


if __name__=='__main__':
    run()

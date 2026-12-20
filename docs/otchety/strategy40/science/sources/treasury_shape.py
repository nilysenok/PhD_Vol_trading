"""One US Treasury publication. No price fields, returns, historical trading or link following."""
from datetime import date
from decimal import Decimal
import json
from urllib.parse import urlencode
from urllib.request import build_opener, Request

from bank_shape import digest, write
from cbr_fx import HERE, MAX, NoRedirect, need

URL='https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query'
T=date(2021,8,26)
PARTS=['comp_accepted','primary_dealer_accepted','direct_bidder_accepted','indirect_bidder_accepted']
KEYS=['auction_date','announcemt_date','cusip','security_type','security_term','reopening',
      'inflation_index_security','offering_amt','bid_to_cover_ratio']+PARTS
PDF=[61985937500,12444302500,11688800000,37852835000]


def url():
    params={'fields':','.join(KEYS),'filter':f'auction_date:eq:{T},security_type:eq:Note',
            'page[size]':10,'format':'json'}
    return URL+'?'+urlencode(params)


def distinct(pairs):
    result=dict(pairs)
    need(len(result)==len(pairs),'duplicate key')
    return result


def decode(raw):
    need(0<len(raw)<=MAX,'length')
    data=json.loads(raw,object_pairs_hook=distinct)
    rows=data['data']
    info=data['meta']
    need(0<len(rows)==info['total-count']<=10 and info['total-pages']==1,'pagination')
    return rows


def shape(raw):
    rows=decode(raw)
    for r in rows:
        need(set(r)==set(KEYS) and r['auction_date']==T.isoformat()
             and r['security_type']=='Note','scope')
        need(date(2015,1,1)<=date.fromisoformat(r['announcemt_date'])<T,'announcement')
    a,=[x for x in rows if x['cusip']=='91282CCV1']
    need(a['security_term']=='7-Year','term')
    parts=[Decimal(a[k]) for k in PARTS]
    need(all(x.is_finite() and x>0 for x in parts) and parts[0]==sum(parts[1:]),'sum')
    scale,=[k for k in (1,1000,1000000) if [k*x for x in parts]==PDF]
    return dict(records=len(rows),factor=scale,verified=4,fields=len(KEYS))


def fetch(addr):
    req=Request(addr,headers={'Accept':'application/json','User-Agent':'ResearchSourceCoverage/1.0'})
    with build_opener(NoRedirect).open(req,timeout=30) as f:
        need(f.geturl()==addr and f.status==200,'route')
        return f.read(MAX+1)


def run():
    with (HERE/'treasury_shape_01.jsonl').open('x') as out:
        names=['treasury_shape.py','test_treasury_shape.py','TREASURY.md','bank_shape.py','cbr_fx.py']
        write(out,'START',code={p:digest((HERE/p).read_bytes()) for p in names},url=url())
        try:
            raw=fetch(url())
            write(out,'RECEIVED',size=len(raw),sha=digest(raw))
            result=shape(raw)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,status=getattr(e,'code',None),reason=str(e)[:160])
            raise
        write(out,'PASS',**result)
        print(result)


if __name__=='__main__':
    run()

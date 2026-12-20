"""Second, local-only proof of the calendar. No market data or model code."""
from collections import Counter
from datetime import date,timedelta
from fractions import Fraction
import json
from urllib.parse import urlsplit,parse_qs

from bank_shape import HERE,ROOT,need,digest,write

PIN='58160d5625df33a3280dbd29726faafc58a50e6bd80211b326725fece410b447'
FIRST=date(2015,1,1)
LAST=date(2021,12,28)
KEYS=set(('auction_date announcemt_date cusip security_type security_term reopening '
          'inflation_index_security offering_amt bid_to_cover_ratio comp_accepted '
          'primary_dealer_accepted direct_bidder_accepted indirect_bidder_accepted').split())
DOCS={
'9128285T3':('2018-12-27',7,5752350000,4678000000,21557978300,31988328300),
'912828YW4':('2019-12-09',3,10250500000,9018000000,18574940000,37843440000),
'91282CCV1':('2021-08-26',7,12444302500,11688800000,37852835000,61985937500)}


def checked(p,sha,size=None):
    need(p.resolve(strict=True)==p,'file')
    raw=p.read_bytes()
    need(digest(raw)==sha and (size is None or size==len(raw)),'hash or size')
    return raw


def verify_link(url,lo,hi):
    s=urlsplit(url)
    need(s.scheme=='https' and s.netloc=='api.fiscaldata.treasury.gov' and
         s.path=='/services/api/fiscal_service/v1/accounting/od/auctions_query','host')
    params=parse_qs(s.query,strict_parsing=True)
    f,=params['filter']
    need(f==f'auction_date:gte:{lo},auction_date:lte:{hi},announcemt_date:gte:2015-01-01,'
         'security_type:eq:Note,security_term:in:(3-Year,7-Year)','range')
    cols,=params['fields']
    need(set(cols.split(','))==KEYS and len(cols.split(','))==13,'columns')


def numeric(row):
    values=[Fraction(row[k+'_accepted']) for k in ['primary_dealer','direct_bidder','indirect_bidder','comp']]
    p,d,i,c=values
    need(all(x>0 and x.denominator==1 for x in values) and c==p+d+i,'partition')
    need(Fraction(row['offering_amt'])>=c and Fraction(row['bid_to_cover_ratio'])>0,'offer')
    return (p/c,d/c,i/c),values


def calendar(rows):
    by_month={3:{},7:{}}
    repeat=[]
    docs={}
    gaps=[]
    for row in rows:
        day=date.fromisoformat(row['auction_date'])
        ann=date.fromisoformat(row['announcemt_date'])
        need(FIRST<=ann<day<=LAST and row['security_type']=='Note' and
             row['inflation_index_security']=='No' and row['reopening'] in ('Yes','No'),'scope')
        gaps.append((day-ann).days)
        key=day.year*12+day.month-1
        term={'3-Year':3,'7-Year':7}[row['security_term']]
        book=by_month[term]
        share,amounts=numeric(row)
        need(key not in book,'duplicate month')
        book[key]=(day,share,row['reopening']=='No')
        if row['reopening']=='Yes':
            code=row['cusip']
            repeat.append((str(day),code,sum(r['cusip']==code for r in rows)))
        if row['cusip'] in DOCS:
            docs[row['cusip']]=(str(day),term,*amounts)
        if row['cusip']=='91282CCV1':
            need(str(ann)=='2021-08-19' and Fraction(row['offering_amt'])==62000000000,'offer PDF')
    need(docs==DOCS,'PDF amounts')
    stamps=[r['auction_date'] for r in rows]
    need(len(stamps)==len(set(stamps))==167 and stamps==sorted(stamps),'days')
    for t,b in by_month.items():
        need(len(b)==(84 if t==3 else 83),'dates by term')
        for x,y in zip(list(b.values()),list(b.values())[1:]):
            need(all(a!=c for a,c in zip(x[1],y[1])),'share repeats')
    return by_month,dict(days=len(rows),reopened=repeat,lead=dict(Counter(gaps)),amounts=12)


def frequencies(books):
    def split(when,lag):
        d=[v+timedelta(days=lag) for v in when]
        return [sum(int(v.year<=2018) for v in d),sum(date(2019,1,1)<=v<=date(2021,12,30) for v in d)]
    periods=set(range(2015*12,2022*12))
    result={}
    for t,book in books.items():
        miss=sorted(periods-set(book))
        primary={k:v[0] for k,v in book.items() if v[2]}
        adjacent=[v for k,v in primary.items() if k-1 in primary]
        result[str(t)]=dict(missing=[(k//12,k%12+1) for k in miss])
        for lag in (2,3):
            result[str(t)][str(lag)]=dict(all=split([v[0] for v in book.values()],lag),
                                          primary=split(primary.values(),lag),adjacent=split(adjacent,lag))
    common=[max(books[t][k][0] for t in (3,7)) for k in periods
            if all(k in books[t] and books[t][k][2] for t in (3,7))]
    result['common_primary']={str(lag):split(common,lag) for lag in (2,3)}
    return result


def run():
    with (HERE/'treasury_check_01.jsonl').open('x') as out:
        names=['TREASURY_CHECK.md','treasury_check.py','test_treasury_check.py','bank_shape.py','cbr_fx.py']
        write(out,'START',source=PIN,code={p:digest((HERE/p).read_bytes()) for p in names})
        try:
            records=list(map(json.loads,checked(HERE/'treasury_01.jsonl',PIN).splitlines()))
            need([r['event'] for r in records]==['START']+8*['QUERY','RECEIVED','CHECKED']+['PASS'],'stages')
            years=[]
            for i,name in enumerate(['all']+list(map(str,range(2015,2022)))):
                a,b,c=records[1+3*i:4+3*i]
                need(a['name']==b['name']==c['name']==name,'slot')
                lo,hi=(FIRST,LAST) if not i else (date(int(name),1,1),min(LAST,date(int(name),12,31)))
                verify_link(a['url'],lo,hi)
                raw=checked(ROOT/'treasury_01'/(name+'.json'),b['sha'],b['size'])
                block=json.loads(raw)
                rows=block['data']
                need(len(rows)==block['meta']['total-count']==c['records'] and
                     all(set(r)==KEYS and lo<=date.fromisoformat(r['auction_date'])<=hi for r in rows),'content')
                if i==0:
                    full=rows
                else:
                    years.extend(rows)
                write(out,'PIN',name=name,sha=b['sha'],size=b['size'],n=len(rows))
            need(years==full,'years')
            books,info=calendar(full)
            result=frequencies(books)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,reason=str(e)[:160])
            raise
        write(out,'PASS',calendar=result,**info)
        print(info,result)


if __name__=='__main__':
    run()

"""Cross-check only authenticated synthetic books. No signal generation or financial callback."""
from collections import defaultdict
from datetime import date
import pandas as pd
from r05_adapter import require
from s504.prefix import compare
from s504.settle import postings
from s505.artificial import cases
from s505.engine import recover
from s505.schema import DAY
from s505.coverage import Case,LABELS,MANDATORY,memberships,matched,MONEY,WIDE


def add(result,name,tables):
    trace=postings(tables['positions'],tables['trades'])
    orders={}
    for q in tables['requests'].itertuples(index=False):
        k=q.known.date(),q.ticker,q.kind
        require(k not in orders and q.night==(q.kind=='NIGHT'),'leg')
        orders[k]=q
    require(set(trace.proof)=={(r.ticker,r.entry) for r in orders.values() if pd.notna(r.entry)},
            'leg/trade mismatch')
    result[name]=orders,trace,tables.get('context',tables.get('opportunity'))


def identity(a,b):
    # Cash diagnostics can diverge after different bookings. Orders cannot use them.
    require(a.keys()==b.keys(),'order keys')
    for k,r in a.items():
        other=b[k]
        for x,y in zip(r[:-4],other[:-4]):
            require((pd.isna(x) and pd.isna(y)) or x==y,'order identity')


def approved(books):
    ref,proof,frame=books['E_REF']
    signals=recover(frame,{k:books[k][2] for k in DAY})
    require(all(k[2]=='NIGHT' for k in ref),'evening ID')
    base=books['N'][0]
    keys={(d,p,z) for (d,p),q in signals.items() if q.f.t for z in ('FIRST','AGAIN')}
    require(set(base)==keys,'all day legs')
    before={k:v for k,v in base.items() if k[2]=='FIRST'}
    for name in DAY:
        orders,left,_=books[name]
        union,both,_=books['E_'+name]
        require(set(orders)==keys,'day universe')
        identity(before,{k:v for k,v in orders.items() if k[2]=='FIRST'})
        identity({**ref,**orders},union)
        compare({**proof.proof,**left.proof},both.proof,union=True)
        for k,r in orders.items():
            if k[2]!='AGAIN':
                continue
            d,p,_=k
            first=before[d,p,'FIRST']
            state='X' if first.result=='CANCEL' else 'Y' if first.result=='CLOSED' else ''
            s=signals[d,p]
            mech=books['M'][0][k]
            require(state==r.state==mech.state and r.obstacles==mech.obstacles,'changed state')
            if r.obstacles:
                require(not r.accepted and pd.isna(r.entry),'occupied')
            elif s.rule(name,state):
                identity({k:r},{k:mech})
            else:
                require(not r.accepted and r.result=='FILTER' and pd.isna(r.entry),'declined')
    return signals


def sample(books,signals,pre):
    rows={(part,label):[] for part in (1,2) for label in LABELS}
    for key,r in books[pre+'M'][0].items():
        d,p,kind=key
        if kind!='AGAIN' or pd.isna(r.entry):
            continue
        f=signals[d,p].f
        arm=1+(d.year>=2019)
        for label,denom,band,group in memberships(f,r.state):
            offers,evidence,_=books[pre+denom]
            require(offers[key].entry==r.entry and offers[key].state==r.state,'missing control')
            k=p,r.entry
            c=evidence.proof[k]
            rows[arm,label].append(Case(d,p,f.t,r.state,f.depth,band,group,c.result,
                                         evidence.local[k],c.exact))
    return rows


def matrix_dates(books,pre):
    from r05_adapter import PAPERS
    groups=defaultdict(list)
    for d,t,i,cycle in cases():
        for j,p in enumerate(PAPERS):
            mode=(j+i)%17
            k=d,p,'AGAIN'
            r=books[pre+'M'][0].get(k)
            if mode>=14:
                require(r is None,'unplanned event')
                continue
            require(r and r.state==('Y' if mode>=7 else 'X') and pd.notna(r.entry) and
                    r.entry==pd.Timestamp(d)+pd.Timedelta(minutes=600+10*(t+12)),'matrix fill')
            groups[1+(d.year>=2019),t,mode].append((d,p))
    require(len(groups)==56,'all slots')
    result={}
    for part in (1,2):
        assigned=[v for (k,t,j),v in groups.items() if k==part]
        years=range(2015,2019) if part==1 else range(2019,2022)
        minimum=min(len({d for d,p in v if d.year!=y}) for y in years for v in assigned)
        tickers=min(len({d for d,p in v if p!=z}) for z in PAPERS for v in assigned)
        require(minimum==(25 if part==1 else 22) and tickers==32,'assigned dates')
        result[str(part)]=[minimum,tickers]
    return result


def verify(books,mode):
    signals=approved(books)
    result={'primary':len(MONEY),'extra':len(WIDE),'count':0,'supported':0,'core':0,'empty':0,
            'weights':[],'minimum_dates':None,'minimum_papers':None,'activation':{}}
    for a,b in MONEY+WIDE:
        compare(books[a][1].proof,books[b][1].proof)
    for pre in ('','E_'):
        if mode=='matrix':
            result['activation'][pre or 'day']=matrix_dates(books,pre)
        for (_,label),observations in sample(books,signals,pre).items():
            m=matched(label,observations)
            result['count']+=1
            if m['status']=='SUPPORTED':
                result['supported']+=1
                result['core']+=int(label in MANDATORY)
            if m['weight']:
                result['weights'].append(m['weight'])
                for field,k in (('minimum_dates','dates'),('minimum_papers','tickers')):
                    result[field]=min([x[k] for x in m['matched']]+[result[field] or 10**6])
            else:
                result['empty']+=1
                require(m['deltas'] is None,'unknown as zero')
    require(result['count']==88,'coverage')
    if mode=='matrix':
        require(result['supported']==88 and result['core']==40 and
                result['minimum_dates']>=68 and result['minimum_papers']==17,'matrix support')
    if mode=='cash':
        require(result['empty']==88,'unexpected cash support')
    return result

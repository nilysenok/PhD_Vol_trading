"""Pure exact C113 background counters, independent stdlib implementation."""
from datetime import datetime,timedelta
from fractions import Fraction
from itertools import product
import re

TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
CELLS=tuple(''.join(map(str,c)) for c in product((0,1),repeat=4))
KEYS=('*',)+CELLS+tuple(c+':'+str(z) for c in CELLS for z in (0,1))


def need(ok,message):
    if not ok:raise ValueError(message)


def integer(value):
    need(type(value) is int,'Expected exact integer')
    return value


def timestamp(value):
    need(type(value) is datetime and value.tzinfo is None,'Expected naive stdlib datetime')
    return value


def cell(value):
    need(type(value) is tuple and len(value)==4 and all(type(v) is int and v in (0,1) for v in value),'Expected tuple4int bits')
    return ''.join(map(str,value))


def start_slot(ticker,start,strategy):
    need(type(ticker) is str and ticker in TICKERS,'Unknown ticker')
    day=start.replace(hour=0,minute=0,second=0,microsecond=0)
    width=41 if strategy=='S5' else 36
    expected=day+timedelta(minutes=660+10*((day.toordinal()+TICKERS.index(ticker))%width))
    need(start.weekday()<5 and start==expected,'Invalid scheduled start')


def selected_rows(rows,strategy,cutoff):
    chosen=[];seen=set()
    for row in rows:
        start=timestamp(row['start'])
        if start<datetime(2014,1,1) or start+timedelta(minutes=10)>=cutoff:continue
        end=timestamp(row['end'])
        if end>=cutoff:continue
        if start<datetime(2014,1,1):continue
        ticker=row['ticker'];start_slot(ticker,start,strategy)
        midnight=end.replace(hour=0,minute=0,second=0,microsecond=0)
        next_day=start.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)
        while next_day.weekday()>=5:next_day+=timedelta(days=1)
        need(end==midnight and end>next_day,'Invalid observed whole exit-day end')
        key=(ticker,start.date());need(key not in seen,'Duplicate physical stock-day');seen.add(key)
        c=cell(row['c']);z=integer(row['z']);need(z in (0,1),'Bad z bit')
        y,w,a=map(integer,(row['Y'],row['W'],row['A']))
        need(0<=w<=a,'Invalid joint state')
        chosen.append(dict(ticker=ticker,start=start,end=end,c=c,z=z,Y=y,W=w,A=a))
    return sorted(chosen,key=lambda r:(r['start'],r['ticker']))


def fit(rows,strategy,cutoff,lam=100,shift=False):
    need(strategy in ('S5','S6'),'Unknown model strategy')
    timestamp(cutoff);integer(lam);need(lam in (50,100,200),'Unsupported shrinkage')
    need(cutoff.year>=2015 and cutoff.month in (1,7) and cutoff.day==1 and cutoff==cutoff.replace(hour=0,minute=0,second=0,microsecond=0),'Invalid snapshot cutoff')
    need(type(shift) is bool,'Shift must be bool')
    chosen=selected_rows(rows,strategy,cutoff)
    snapshot=dict(strategy=strategy,cutoff=cutoff.isoformat(),lam=lam,shift=shift,
        status='VALID' if len(chosen)>=1000 else 'COLD',N=len(chosen),
        selected=[r['ticker']+'|'+r['start'].isoformat() for r in chosen],buckets={})
    if len(chosen)<1000:return snapshot
    if shift:
        for ticker in TICKERS:
            group=[r for r in chosen if r['ticker']==ticker]
            values=[(r['c'],r['z']) for r in group]
            for i,row in enumerate(group):row['c'],row['z']=values[(i+17)%len(group)]
    counts={key:dict(n=0,sum=0,joint={}) for key in KEYS}
    for row in chosen:
        for key in ('*',row['c'],row['c']+':'+str(row['z'])):
            b=counts[key];b['n']+=1;b['sum']+=row['Y']
            if ':' not in key:
                state=(row['W'],row['A']);b['joint'][state]=b['joint'].get(state,0)+1
    snapshot['buckets']={key:dict(n=b['n'],sum=str(b['sum']),joint=[
        [str(w),str(a),n] for (w,a),n in sorted(b['joint'].items())]) for key,b in counts.items()}
    return snapshot


def decimal(value):
    need(type(value) is str and re.fullmatch(r'0|-?[1-9][0-9]*',value) is not None,'Noncanonical integer string')
    return int(value)


def checked(snapshot):
    need(set(snapshot)=={'strategy','cutoff','lam','shift','status','N','selected','buckets'},'Snapshot schema')
    need(snapshot['strategy'] in ('S5','S6'),'Snapshot strategy')
    need(type(snapshot['lam']) is int and snapshot['lam'] in (50,100,200) and type(snapshot['shift']) is bool,'Snapshot parameters')
    cutoff=datetime.fromisoformat(snapshot['cutoff']);timestamp(cutoff)
    need(cutoff.isoformat()==snapshot['cutoff'],'Noncanonical cutoff')
    n=integer(snapshot['N']);need(n>=0 and len(snapshot['selected'])==n,'Snapshot support')
    identities=[];physical=set()
    for identifier in snapshot['selected']:
        need(type(identifier) is str and identifier.count('|')==1,'Invalid selected ID')
        ticker,stamp=identifier.split('|');start=datetime.fromisoformat(stamp);timestamp(start)
        start_slot(ticker,start,snapshot['strategy'])
        need(stamp==start.isoformat() and datetime(2014,1,1)<=start and start+timedelta(minutes=10)<cutoff,'Invalid selected time')
        key=(ticker,start.date());need(key not in physical,'Duplicate selected physical day');physical.add(key)
        identities.append((start,ticker))
    need(identities==sorted(identities),'Selected order')
    need(snapshot['status']==('VALID' if n>=1000 else 'COLD'),'Snapshot status')
    if n<1000:
        need(snapshot['buckets']=={},'Cold has buckets');return None
    need(set(snapshot['buckets'])==set(KEYS),'Snapshot bucket inventory')
    result={}
    for key,b in snapshot['buckets'].items():
        need(set(b)=={'n','sum','joint'},'Bucket schema')
        count=integer(b['n']);need(count>=0,'Negative count');total=decimal(b['sum']);states={}
        for w,a,k in b['joint']:
            w,a=decimal(w),decimal(a);integer(k)
            need(0<=w<=a and k>0 and (w,a) not in states,'Invalid joint count');states[w,a]=k
        need([(w,a) for w,a in states]==sorted(states),'Joint order')
        need((not states if ':' in key else sum(states.values())==count),'Joint total')
        need(count>0 or total==0,'Empty bucket sum')
        result[key]=(count,total,states)
    check_totals(result,n)
    return result


def check_totals(b,n):
    need(b['*'][0]==n,'Global N')
    need(sum(b[c][0] for c in CELLS)==n and sum(b[c][1] for c in CELLS)==b['*'][1],'Cell total')
    joint={}
    for c in CELLS:
        need(sum(b[c+':'+str(z)][0] for z in (0,1))==b[c][0] and
            sum(b[c+':'+str(z)][1] for z in (0,1))==b[c][1],'Subgroup total')
        for key,count in b[c][2].items():joint[key]=joint.get(key,0)+count
    need(joint==b['*'][2],'Global joint conservation')


def score(snapshot,c,mechanism):
    group=cell(c);integer(mechanism);need(mechanism in (1,2,3),'Unknown mechanism')
    buckets=checked(snapshot)
    if buckets is None:return None,None,False
    n,total,global_joint=buckets['*'];nc,sc,joint=buckets[group];lam=snapshot['lam']
    m0=Fraction(total,n);mc=(sc+lam*m0)/(nc+lam)
    global_ratio=sum((Fraction(w,a)*k for (w,a),k in global_joint.items() if a),Fraction())/n
    local_ratio=sum((Fraction(w,a)*k for (w,a),k in joint.items() if a),Fraction())
    rc=(local_ratio+lam*global_ratio)/(nc+lam)
    if mechanism==3:
        nz,sz,_=buckets[group+':1'];mean=(sz+lam*mc)/(nz+lam)
    else:mean=mc
    admit=mean>150000 and (mechanism!=2 or rc>Fraction(289 if snapshot['strategy']=='S5' else 307,500))
    return mean,rc,bool(admit)

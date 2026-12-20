"""Non-market fixture for control-flow testing only. No inputs, paths or strategy calls."""
from fractions import Fraction
from itertools import product
from .charges import TERMS
from .decide import expected
from .invariants import Difference
from .reconcile import TICKERS,OBJECTIVES
from .selection import omission_keys
from .universe import TABLES,BOOKS,YEARS,EXTRA,D_KEYS,full_keys, STAGES,BANDS
from .weights import FIELDS


def assembly():
    d={k:{} for k in TABLES}
    for t,keys in full_keys().items():
        d[t]={k:{} for k in keys}
    return d


def balances(d):
    empty=dict.fromkeys((*TERMS,'u','exp','buy','sell'),0)
    for i,p in enumerate(BOOKS):
        d['scores'][p,'primary']=dict.fromkeys(OBJECTIVES,0)
        for t in TICKERS:
            d['drawdown'][i,t]={}
            d['loss_pairs'][p,t]={}
            d['days'][p,'t',t]=empty
            for y in range(2015,2022):
                for name,period in [('year',y),('quarter',str(y)+'Q1')]:
                    d['ticker_'+name][i,t,period]=dict(p=p,**empty)
        for field,key in [('all','all'),('month','1'),('part','R1'),('part','R2')]:
            d['days'][p,field,key]=empty
        for y in range(2015,2022):
            for name,key in [('year',str(y)),('quarter',str(y)+'Q1'),('period',str(y)+'-02')]:
                d['days'][p,name,key]=empty
        for t in ('R',*map(str,range(2015,2022))):
            d['C'][i,t]=dict(limit='',gross=0,**empty)
    for label in ('normalized_cut_fullraw','control1','control2','control3'):
        d['scores']['CTRL',label]=dict.fromkeys(OBJECTIVES,0)
    for key,r in d['amounts'].items():
        r.update({k:0 for k in (*TERMS,*('daily_'+x for x in TERMS))})
        r.update(buys=0,closed=0,sides=0,stress1=0,stress5=0,paid='',unit='',hurdle='',breakeven='')
    for r in d['evening'].values():
        r.update({a+'_'+b:0 for a,b in product(TERMS,('day','night','delta'))})
        r.update(day_buys=0,add_net='',add_xs='')
    samples={
        'S':dict(removed=0,open=0,open_removed=0,n=0,top=0,k=0,positive=0,share=''),
        'V':dict(n=0,both=0,out_a=0,out_b=0,net_a=0,net_b=0,k_a=0,k_b=0),
        'O':dict(keys=0,dates=0,tickers=0,loss_dates=0,losses=0,loss_i=0,loss_j=0),
        'P':dict(corr='',loss=0,n=0),
        'composition':dict(net=0,K=0),
        'reservation':dict(negative=0,requests=0),
        'support':dict(dates=0,tickers=0,status='INSUFFICIENT')}
    for name,row in samples.items():
        for r in d[name].values():
            r.update(row)


def grids(d):
    for (a,b,part),v in d['pairs'].items():
        is_extra=(a,b) in EXTRA
        for m in ('net','X','K'):
            v.update({m+'_a':0,m+'_b':0,'delta_'+m:0})
            if m!='net':
                v['pass_'+m]='' if is_extra else 'REJECT'
                for g,n in [('B4',16),('B7',128)]:
                    for m2 in ('n','nmax'):
                        v[m+'_'+g+'_'+m2]='' if is_extra else n
    for key in omission_keys(TICKERS):
        active=key[-2]=='P' or int(key[-1]) in YEARS[key[2]]
        d['omissions'][key]=dict(active=active,effect=0,remainder=0,original=0,change=False)
    for key,v in d['masks'].items():
        n=128 if key[-2]=='B7' else 16
        v.update(U=0,D=0,T='',win_U=0,win_D=0,winner='S6-06:A~AD:R1:K',
                 L=n,n=n,nmax=n,holm=n,N='',corrected='')


def matched(d):
    # Independent fabricated conditional and accounting rows exercise both branches.
    diff={}
    for i,k in enumerate(D_KEYS):
        count=17 if i else 0
        diff[k]=Difference(count,(Fraction(0),)*3,True) if i else Difference(0,(None,)*3,None)
        for label in ('all',*TICKERS,*map(str,YEARS[k[2]])):
            w=count-int(label in TICKERS and i>0)
            if label.isdecimal():
                w=0
            r=dict(stable=True if w else '',weight=w)
            for name in ('original','exact','fresh'):
                for suffix in ('','_sign','_m1','_m2','_num','_den'):
                    r[name+suffix]=int(suffix=='_den') if w else ''
            for s in BANDS:
                scale=2 if s=='left' else 1
                for field in ('buys','dates','papers'):
                    n=scale*w if field=='buys' else w
                    r[s+'_'+field]=r['raw_'+s+'_'+field]=n
            d['sensitivity'][(*k,label)] = r
        core=dict.fromkeys(FIELDS,0 if i else '')
        d['matched'][k]=dict(weight=count,D=core['net'],m1=core['net'],m2=core['net'],**core)
        for s in BANDS:
            scale=2 if s=='left' else 1
            if count:
                for t in TICKERS:
                    d['strata'][(*k,s,t,'alpha')]=dict(n=scale,weight=1,mean=0,contribution=1*0)
            for stage in STAGES:
                n=count*scale
                mass=count if stage=='weighted' else n
                row=dict(buys=n,papers=count,dates=count,mass=mass,**core)
                d['means'][(*k,s,stage)]=row
                if count:
                    for tag in ('free','O_lt_P','inside','j8'):
                        d['boundaries'][(*k,s,stage,tag)]=row
                    if k[0][-1]=='B' and s=='left':
                        for tag in ('earlier','j8'):
                            d['boundaries'][(*k,s,stage,tag)]=dict(
                                row,buys=17,mass=8.5 if stage=='weighted' else 17)
    for key,passed in expected(d['amounts'],{k:dict(pass_X='False',pass_K='False',delta_net=0)
                                               for k in d['pairs']},diff).items():
        d['tests'][key] = dict(passed='' if passed is None else passed,stage='INSUFFICIENT')


def fake(funded=False):
    d=assembly()
    balances(d)
    grids(d)
    if funded:
        active(d)
    matched(d)
    tables={}
    for table,rows in d.items():
        fields=TABLES[table].split()
        tables[table]=[{k:str(v) for k,v in {**dict(zip(fields,key)),**values}.items()}
                       for key,values in rows.items()]
    return tables


def active(d):
    """Two filled purchases per book/year, half of REF evenings displaced by the joint day."""
    def value(n):
        return dict(gn=0,gi=0,b=.003*n,dv=0,u=2*n,fee=.001*n,net=.002*n,rf=0,xs=.002*n,
                    exp=n,buy=n,sell=n)

    def amounts(n):
        row={k:v/17 for k,v in value(n).items() if k in TERMS}
        return dict(**row,**{'daily_'+k:v for k,v in row.items()},buys=n,sides=2*n,closed=n,
                    unit=30 if n else '',hurdle=10 if n else '',paid=10 if n else '',
                    breakeven=15 if n else '',stress1=.0018*n/17,stress5=.001*n/17)

    for i,p in enumerate(BOOKS):
        for (book,field,key) in d['days']:
            if book!=p:
                continue
            n=14 if field in ('all','month') else 2
            if field=='part':
                n=2*len(YEARS[key])
            if field=='t':
                n=14 if key==TICKERS[0] else 0
            d['days'][book,field,key]=value(n)
        for t,y in product(TICKERS,range(2015,2022)):
            row=dict(p=p,**value(2 if t==TICKERS[0] else 0))
            d['ticker_year'][i,t,y]=row
            d['ticker_quarter'][i,t,str(y)+'Q1']=row
        for period in ('R',*map(str,range(2015,2022))):
            n=14 if period=='R' else 2
            d['C'][i,period]=dict(limit=.0015,gross=n*.003,**value(n))
        for part in ('R','R1','R2'):
            n=7 if part=='R' else len(YEARS[part])
            morning=0 if i==0 else n if i>12 else 2*n
            for cohort,count in zip(('all','DAY','NIGHT','prompt'),(2*n,morning,2*n-morning,morning)):
                d['amounts'][p,part,cohort]=amounts(count)
            if part!='R' and morning:
                d['sales'][p,part,'prompt']=amounts(morning)
            if i>12:
                e=d['evening'][p,part]
                e['day_buys']=n
                e['add_net']=e['add_xs']=0
                for field in TERMS:
                    e[field+'_day']=amounts(n)[field]
                    e[field+'_night']=-e[field+'_day']
                if part!='R':
                    x=amounts(n)['net']
                    d['replacement'][p,part,'common','ok']=dict(n=n,ref=x,net=x)
                    d['replacement'][p,part,'sold_day','ok']=dict(n=n,ref=x,net=0)
        d['hours'][p,'all','all']=dict(n=14,**value(14))
        d['trades'][p,'all','all']=dict(n=14,net=.028,gross=.042,fee=.014)
        d['quantiles'][p,'all','all','net']=dict(q10=.002,median=.002,q90=.002)
    for k,row in d['S'].items():
        row.update(n=14,top=.002,removed=1,k=.026,positive=.028,share=1/14)
    for k,row in d['V'].items():
        if k[-1]=='same':
            row.update(n=14,both=1,net_a=.028,net_b=.028,k_a=.026,k_b=.026)

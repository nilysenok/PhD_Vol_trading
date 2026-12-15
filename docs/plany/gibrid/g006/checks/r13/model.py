"""Independent R13 state and policy implementation. No IO or labels at query."""
from fractions import Fraction as Q
from collections import defaultdict
import hashlib,math
import pandas as pd
from exact import atom

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
WIDTHS=(5,22,63)
RULES=('E5','E22','E63','U','A','TA','B','TB','C','TC')
PAIRS=(('A','U'),('A','TA'),('B','A'),('B','TB'),('C','B'),('C','TC'),('C','A'))
BAD=pd.Timestamp('2015-01-20')
ZERO=Q(0)


def sign(x):return int(x>0)-int(x<0)

def choose(mu,prices):
    assert mu>=0 and all(f>0 for f in prices)
    best=0
    for j in (1,2):
        if prices[j]==prices[best]:continue
        diff=atom(mu*(1/prices[j]-1/prices[best]),prices[j]/prices[best])
        if diff.sign()<0:best=j
    return WIDTHS[best]


def build(raw):
    """All output state at t depends only on rows strictly before t."""
    axes={};daily={};records={}
    for name in NAMES:
        own=raw[raw.ticker.eq(name)].sort_values('date');dates=list(own.date);ys=[Q.from_float(float(v)) for v in own.rv]
        axes[name]=(dates,ys);state={};exps=[];backs=[];acc=ZERO;count=0
        for k,t in enumerate(dates):
            v=[];b=[]
            for width in WIDTHS:
                ok=k>=width and not(name=='IRAO' and BAD in dates[k-width:k])
                f=math.fsum(float(a) for a in ys[k-width:k])/width if ok else 0.
                if f>0:v.append(Q.from_float(f));b.append(0)
                else:
                    f=float(acc)/count if count else 0.
                    v.append(Q.from_float(f if f>0 else 1e-4));b.append(1 if f>0 else 2)
            exps.append(tuple(v));backs.append(tuple(b))
            if k>=4 and not(name=='IRAO' and BAD in dates[k-4:k+1]):
                a=ys[k-4:k+1];x=sign(-2*a[0]-a[1]+a[3]+2*a[4]);xp=sign(-a[0]+2*a[1]-2*a[3]+a[4]);state[t]=(x,xp)
            if not(name=='IRAO' and t==BAD):acc+=ys[k];count+=1
        daily[name]=state;records[name]=[]
        quarter_last={t.to_period('Q'):t for t in dates}
        for k,t in enumerate(dates):
            d=dates[k-1] if k else None
            prev=(d.to_period('Q')-1) if d is not None else None
            older=quarter_last.get(prev) if prev is not None else None
            records[name].append(dict(ticker=name,date=t,d=d,old=older,E=exps[k],backs=backs[k],X=None,Xp=None,M=None,Mp=None,donors=(),ok=False))
    for name in NAMES:
        for rec in records[name]:
            d,old=rec['d'],rec['old']
            if d in daily[name]:rec['X'],rec['Xp']=daily[name][d]
            if d is None or old is None:continue
            donors=tuple(j for j in NAMES if j!=name and d in daily[j] and old in daily[j])
            rec['donors']=donors
            if len(donors)>=12:
                rec['M']=sign(sum(daily[j][d][0] for j in donors));rec['Mp']=sign(sum(daily[j][old][0] for j in donors))
            rec['ok']=rec['X'] is not None and rec['M'] is not None and rec['backs']==(0,0,0)
    return axes,records


def aggregate(rows):
    sums=defaultdict(lambda:[0,ZERO]);total=ZERO
    for r in rows:
        y=r['Y'];total+=y
        for key in [('X',r['X']),('Xp',r['Xp']),('M',r['X'],r['M']),('Mp',r['X'],r['Mp'])]:
            sums[key][0]+=1;sums[key][1]+=y
    return dict(n=len(rows),total=total,mu=total/len(rows) if rows else None,sums=dict(sums))


def marginal(m,x,var='X'):
    n,s=m['sums'].get((var,x),(0,ZERO));return (s+22*m['mu'])/(n+22) if n else m['mu']


def conditional(m,x,z,var='M'):
    base=marginal(m,x);nx,sx=m['sums'].get(('X',x),(0,ZERO));n,s=m['sums'].get((var,x,z),(0,ZERO))
    if not nx or not sx or not n:return base
    avg=sx/nx;return base*(s+22*avg)/((n+22)*avg)


def fit(rows,cut):
    rows=[r for r in rows if r['ok'] and r['tp']<cut and not(r['ticker']=='IRAO' and r['tp']==BAD)]
    full=aggregate(rows);quarters=sorted(set(r['tp'].to_period('Q') for r in rows));deleted={}
    for q in quarters:deleted[str(q)]=aggregate([r for r in rows if r['tp'].to_period('Q')!=q])
    bundle=dict(full=full,deleted=deleted,N=0,k=0)
    if full['n']>=22:
        for r in rows:
            info=core(bundle,r)
            if info['supported'] and info['candidate']:
                bundle['N']+=1;bundle['k']+=int(info['stable'])
    return bundle,rows


def core(bundle,row):
    m=bundle['full'];prices=row['E'];x,z=row['X'],row['M']
    if m['n']<22 or not row['ok']:
        return dict(codes={rule:22 for rule in RULES[3:]},supported=False,candidate=False,stable=False,mu0=m['mu'])
    mu0=m['mu'];ma=marginal(m,x);mb=conditional(m,x,z)
    codes={rule:choose(mu,prices) for rule,mu in [('U',mu0),('A',ma),('TA',marginal(m,row['Xp'],'Xp')),('B',mb),('TB',conditional(m,x,row['Mp'],'Mp'))]}
    selected=lambda rule:prices[WIDTHS.index(codes[rule])]
    supported=len(bundle['deleted'])>=2
    for alt in bundle['deleted'].values():
        nc,_=alt['sums'].get(('M',x,z),(0,ZERO));nx,sx=alt['sums'].get(('X',x),(0,ZERO))
        supported &= alt['n']>=22 and nc>0 and sx>0
    candidate=selected('B')!=selected('A')
    stable=supported and candidate
    if stable:
        stable=all(prices[WIDTHS.index(choose(conditional(alt,x,z),prices))]==selected('B') for alt in bundle['deleted'].values())
    return dict(codes=codes,supported=bool(supported),candidate=bool(candidate),stable=bool(stable),mu0=mu0)


def predict(bundle,row):
    out=core(bundle,row);codes=out['codes'];N,k=bundle['N'],bundle['k']
    H=int.from_bytes(hashlib.sha256(f"R13|{row['ticker']}|{row['date']:%Y-%m-%d}".encode('ascii')).digest(),'big')
    if 'A' in codes:
        codes['C']=codes['B'] if out['stable'] and N else codes['A']
        mask=out['supported'] and out['candidate'] and N*H<k*(1<<256) and N>0
        codes['TC']=codes['B'] if mask else codes['A']
    else:mask=False
    out.update(N=N,k=k,H=H,mask=bool(mask),eligible=0<k<N)
    out['levels']={f'E{j}':row['E'][p] for p,j in enumerate(WIDTHS)}
    out['levels'].update({rule:row['E'][WIDTHS.index(code)] for rule,code in codes.items()})
    return out


def attach(axes,records):
    """Separate labels table; call only after state and expert construction."""
    result={}
    for name in NAMES:
        dates,y=axes[name];rows=[]
        for k,rec in enumerate(records[name]):
            r=dict(rec,tp=dates[k+22] if k+22<len(dates) else None,Y=y[k+22] if k+22<len(y) else None)
            if r['tp'] is not None:rows.append(r)
        result[name]=rows
    return result


def at(axes,name,t):
    """Independent direct query; t need not exist in ANY source calendar."""
    from bisect import bisect_left,bisect_right
    dates,y=axes[name];k=bisect_left(dates,t);past=y[:k];ds=dates[:k]
    valid=[v for d,v in zip(ds,past) if not(name=='IRAO' and d==BAD)]
    E=[];backs=[]
    for width in WIDTHS:
        value=math.fsum(float(v) for v in past[-width:])/width if k>=width and not(name=='IRAO' and BAD in ds[-width:]) else 0.
        if value>0:backs.append(0)
        else:
            value=math.fsum(float(v) for v in valid)/len(valid) if valid else 0.
            backs.append(1 if value>0 else 2)
            if value<=0:value=1e-4
        E.append(Q.from_float(value))
    d=ds[-1] if ds else None;old=None
    if d is not None:
        prev=d.to_period('Q')-1;pos=bisect_right(ds,prev.end_time)-1
        if pos>=0 and ds[pos].to_period('Q')==prev:old=ds[pos]
    def local(j,day):
        dd,yy=axes[j]
        if day is None:return None
        p=bisect_left(dd,day)
        if p>=len(dd) or dd[p]!=day or p<4:return None
        if j=='IRAO' and BAD in dd[p-4:p+1]:return None
        a=yy[p-4:p+1]
        return sign(-2*a[0]-a[1]+a[3]+2*a[4]),sign(-a[0]+2*a[1]-2*a[3]+a[4])
    own=local(name,d);donors=tuple(j for j in NAMES if j!=name and local(j,d) is not None and local(j,old) is not None)
    m=sign(sum(local(j,d)[0] for j in donors)) if len(donors)>=12 else None
    mp=sign(sum(local(j,old)[0] for j in donors)) if len(donors)>=12 else None
    return dict(ticker=name,date=t,d=d,old=old,E=tuple(E),backs=tuple(backs),X=own[0] if own else None,Xp=own[1] if own else None,M=m,Mp=mp,donors=donors,ok=own is not None and m is not None and tuple(backs)==(0,0,0))

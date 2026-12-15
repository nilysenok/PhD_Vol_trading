"""R10A aeea24396: independent primary implementation, pure functions only."""
from dataclasses import dataclass,field
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import numpy as np
import pandas as pd

TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
H=(1,5,22)
EXPERTS=(5,22,63)
RULES=('E5','E22','E63','P0','A','B','C','V')
POLICIES=('P0','A','B','C','V')
CONTRASTS=(('A','P0'),('B','A'),('C','B'),('C','V'))
BAD=pd.Timestamp('2015-01-20')
PRIOR=1e-4


class PrefixSum:
    """Exactly rounded sum of the binary64 inputs, without quadratic prefix scans."""
    def __init__(self):self.num=0;self.den=1;self.n=0
    def add(self,value):
        a,b=float(value).as_integer_ratio()
        if b>self.den:self.num*=b//self.den;self.den=b
        self.num+=a*(self.den//b);self.n+=1
    def value(self):return float(Fraction(self.num,self.den))


def daily_energy(table):
    """All input bars already date-bounded. Only exact51 scheduled grid slots enter e."""
    rows=table.sort_values('timestamp').copy()
    stamps=pd.DatetimeIndex(rows.timestamp)
    assert stamps.is_unique and stamps.is_monotonic_increasing and not stamps.hasnans
    delta=stamps-stamps.normalize()
    grid=pd.to_timedelta(np.arange(600,1101,10),unit='min')
    rows=rows.loc[delta.isin(grid)].copy();rows['date']=rows.timestamp.dt.normalize()
    records=[]
    for date,q in rows.groupby('date',sort=True):
        op=q.open.to_numpy(float);cl=q.close.to_numpy(float)
        late=((q.timestamp-q.date).dt.total_seconds()/60).isin([1080,1090,1100]).to_numpy()
        rec=dict(date=date,e=np.nan,M=1,Z=0,reason='invalid',late=np.nan,other=np.nan,total=np.nan,z_precision=0,z_margin80='')
        if not (np.isfinite(op)&np.isfinite(cl)&(op>0)&(cl>0)).all():records.append(rec);continue
        powers=[]
        for a,b in zip(op,cl):
            ratio=b/a
            r=math.log(ratio) if math.isfinite(ratio) and ratio>0 else math.log(b)-math.log(a)
            powers.append(r*r)
        total=math.fsum(powers);L=math.fsum(powers[j] for j in np.flatnonzero(late));O=math.fsum(powers[j] for j in np.flatnonzero(~late))
        rec.update(late=L,other=O,total=total)
        if not late.any():rec['reason']='no_late'
        elif not math.isfinite(total):rec['reason']='invalid'
        elif total<=0:rec['reason']='zero'
        else:
            bit=int(L>O);precision=64;margin=''
            if abs(L-O)<1e-12*total:
                with localcontext() as context:
                    context.prec=80
                    p=[(Decimal.from_float(float(b))/Decimal.from_float(float(a))).ln()**2 for a,b in zip(op,cl)]
                    left=sum((p[j] for j in np.flatnonzero(late)),Decimal(0));right=sum((p[j] for j in np.flatnonzero(~late)),Decimal(0))
                    bit=int(left>right);margin=str(left-right);precision=80
            rec.update(e=L/total,M=0,Z=bit,reason='ok',z_precision=precision,z_margin80=margin)
        records.append(rec)
    return pd.DataFrame(records,columns=['date','e','M','Z','reason','late','other','total','z_precision','z_margin80']).set_index('date')


@dataclass
class History:
    name:str
    dates:pd.DatetimeIndex
    y:np.ndarray
    exps:np.ndarray
    backs:np.ndarray
    measured:pd.DataFrame
    R:np.ndarray
    P:np.ndarray
    support:np.ndarray
    cached:dict=field(default_factory=dict)


def history(name,raw,daily):
    q=raw.loc[raw.ticker.eq(name)].sort_values('date');dates=pd.DatetimeIndex(q.date)
    y=q.rv.to_numpy(float);assert dates.is_unique and dates.is_monotonic_increasing
    n=len(q);valid=np.isfinite(y)&(y>=0)
    if name=='IRAO':valid &= dates!=BAD
    exp=np.full((n+1,3),PRIOR);back=np.full((n+1,3),2,dtype=np.int8);acc=PrefixSum()
    for pos in range(n+1):
        if pos and valid[pos-1]:acc.add(y[pos-1])
        fallback=acc.value()/acc.n if acc.n else 0.
        fallback_ok=math.isfinite(fallback) and fallback>0
        for j,width in enumerate(EXPERTS):
            if pos>=width and valid[pos-width:pos].all():
                value=math.fsum(y[pos-width:pos])/width
                if value>0:exp[pos,j]=value;back[pos,j]=0;continue
            exp[pos,j]=fallback if fallback_ok else PRIOR;back[pos,j]=1 if fallback_ok else 2
    aligned=daily.reindex(dates).copy();missing=aligned.M.isna()
    aligned.loc[missing,['M','Z','reason']]=[1,0,'no_day']
    if name=='IRAO':aligned.loc[dates==BAD,['e','M','Z','reason']]=[np.nan,1,0,'unknown']
    aligned['M']=aligned.M.astype(int);aligned['Z']=aligned.Z.astype(int)
    R=np.full(n,np.nan)
    for j in range(4,n):
        if aligned.M.iloc[j-4:j+1].eq(0).all():R[j]=int(aligned.Z.iloc[j-4:j+1].nunique()==1)
    P=np.full(n,np.nan)
    if n>22:P[22:]=R[:-22]
    support=np.isfinite(R)&np.isfinite(P)
    return History(name,dates,y,exp,back,aligned,R,P,support)


def query(hist,dates,h):
    dates=pd.DatetimeIndex(dates);positions=hist.dates.searchsorted(dates,side='left')
    rows=[]
    for t,pos in zip(dates,positions):
        rec=dict(ticker=hist.name,t=t,h=h,d=pd.NaT,M=1,Z=0,reason='unknown',e=np.nan,R=np.nan,P=np.nan,support=0,z_precision=0)
        for j,m in enumerate(EXPERTS):rec[f'E{m}']=hist.exps[pos,j];rec[f'E{m}_back']=int(hist.backs[pos,j])
        if pos:
            d=pos-1;measure=hist.measured.iloc[d]
            rec.update(d=hist.dates[d],M=int(measure.M),Z=int(measure.Z),reason=measure.reason,e=measure.e,R=hist.R[d],P=hist.P[d],support=int(hist.support[d]),z_precision=int(measure.z_precision) if pd.notna(measure.z_precision) else 0)
        assert pd.isna(rec['d']) or rec['d']<t
        rows.append(rec)
    return pd.DataFrame(rows,columns=['ticker','t','h','d','M','Z','reason','e','R','P','support','z_precision',*[f'E{m}' for m in EXPERTS],*[f'E{m}_back' for m in EXPERTS]])


def relative_scores(y,forecasts):
    out=np.empty_like(forecasts,dtype=float)
    for k,(target,f) in enumerate(zip(y,forecasts)):
        ratio=target/f[1]
        for j in range(3):
            if j==1 or f[j]==f[1]:out[k,j]=0.;continue
            a=math.log(f[j]/f[1]);out[k,j]=ratio*math.expm1(-a)+a
    assert np.isfinite(out).all();assert (out[:,1]==0).all()
    return out


def cell_keys():
    return [(),(0,),(1,),(0,0),(0,1),*[(0,z,'R',r) for z in (0,1) for r in (0,1)],*[(0,z,'P',r) for z in (0,1) for r in (0,1)]]


def fit_scores(scores,features):
    """Literal p16. A constant split can still repeat shrinkage; no extra fallback."""
    n=len(scores);out={}
    def add(key,mask,parent=None):
        s=np.array([math.fsum(scores[mask,j]) for j in range(3)]);count=int(mask.sum())
        q=s/(count+22) if parent is None else (s+22*out[parent]['q'])/(count+22)
        index=int(np.argmin(q)) if count>=22 else (1 if parent is None else out[parent]['index'])
        out[key]=dict(n=count,s=s,q=q,index=index)
    add((),np.ones(n,bool))
    M=features.M.to_numpy(int);Z=features.Z.to_numpy(int);S=features.support.to_numpy(bool)
    for v in (0,1):add((v,),M==v,())
    for z in (0,1):add((0,z),(M==0)&(Z==z),(0,))
    for var in ('R','P'):
        x=features[var].to_numpy(float)
        for z in (0,1):
            for v in (0,1):add((0,z,var,v),(M==0)&(Z==z)&S&(x==v),(0,z))
    if n<22:
        for model in out.values():model['index']=1
    return out


def training_data(hist,cut,h,exclude_break=True):
    target=hist.dates[h:];origin=hist.dates[:-h];y=hist.y[h:]
    mask=(target<pd.Timestamp(cut))&np.isfinite(y)&(y>=0)
    if exclude_break and hist.name=='IRAO':mask &= target!=BAD
    if h not in hist.cached:hist.cached[h]=query(hist,origin,h)
    x=hist.cached[h].loc[mask].copy();x['tp']=target[mask];x['Y']=y[mask]
    return x


def training(hist,cut,h):
    x=training_data(hist,cut,h);experts=x[[f'E{m}' for m in EXPERTS]].to_numpy()
    return fit_scores(relative_scores(x.Y.to_numpy(),experts),x),len(x)


def predict(features,params):
    result=features.copy();indices={name:[] for name in POLICIES}
    for row in features.itertuples():
        p0=params[()]['index'];a=params[(row.M,)]['index'];b=params[(0,row.Z)]['index'] if row.M==0 else a
        c=params[(0,row.Z,'R',int(row.R))]['index'] if row.support else b
        v=params[(0,row.Z,'P',int(row.P))]['index'] if row.support else b
        for name,value in zip(POLICIES,(p0,a,b,c,v)):indices[name].append(value)
    exp=features[[f'E{m}' for m in EXPERTS]].to_numpy()
    for name in POLICIES:
        idx=np.array(indices[name],int);result[name]=exp[np.arange(len(exp)),idx];result[name+'_idx']=np.asarray(EXPERTS)[idx]
    return result


def attach_labels(hist,frame,h,start,end):
    out=frame.copy();out['tp']=pd.NaT;out['Y']=np.nan;out['label_status']='beyond_prefix'
    for k,t in enumerate(out.t):
        j=hist.dates.searchsorted(t);assert j<len(hist.dates) and hist.dates[j]==t
        if j+h>=len(hist.dates):continue
        tp=hist.dates[j+h]
        if not pd.Timestamp(start)<=tp<=pd.Timestamp(end):out.loc[out.index[k],'label_status']='outside_block';continue
        out.loc[out.index[k],['tp','Y']]=[tp,hist.y[j+h]];out.loc[out.index[k],'label_status']='positive' if hist.y[j+h]>0 else 'zero'
    return out

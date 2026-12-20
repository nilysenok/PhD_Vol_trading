"""Cross-sectional alignment check. No forecasting labels, only two A558 prefixes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..waves_884.bars import NAMES, ENDS, START, SOURCES, parts522, ref, require
from . import check_sixth

HERE=Path(__file__).resolve().parent


def slots(minutes,close,day,axis,bad):
    result=np.full((len(axis),50),np.nan)
    valid=((day[1:]==day[:-1])&(minutes[:-1]>=600)&(minutes[1:]<=1100)&
           (minutes[1:]-minutes[:-1]==10)&(day[1:]>=axis[0])&(day[1:]!=bad))
    r=np.flatnonzero(valid)
    positions=axis.searchsorted(day[r])
    np.testing.assert_array_equal(axis[positions],day[r])
    result[positions,(minutes[r]-600)//10]=np.log(close[r+1]/close[r])
    return result


def daily(R):
    mask=np.isfinite(R)
    count=mask.sum(-1,keepdims=True)-mask
    own=np.where(mask,R,0.)
    mean=(own.sum(-1,keepdims=True)-own)/np.maximum(1,count)
    square=own**2
    energy=(square.sum(-1,keepdims=True)-square)/np.maximum(1,count)
    sumday=lambda a:a.sum(axis=1)
    def score(signal):
        valid=(count>=8)&np.isfinite(signal)
        x=np.where(valid,signal,0.)
        y=np.where(valid,mean,0.)
        xx=sumday(x*x)
        denom=np.sqrt(xx*sumday(y*y))
        def div(a,b):
            return np.divide(a,b,out=np.full_like(b,np.nan),where=(b>0)&(sumday(valid)>=10))
        return (div(sumday(x*y),denom),
                div(sumday(np.where((x<0)&(y<0),x*y,np.where((x>0)&(y>0),-x*y,0.))),denom),
                div(-sumday(x*abs(x)),xx),
                div(sumday(y*y),sumday(np.where(valid,energy,0.))))
    a,b,c,e=score(R)
    return np.stack([a,b,c,score(np.roll(R,-17,axis=1))[0],e])


def causal(D):
    ok=np.isfinite(D)
    n=ok.cumsum(axis=1)-ok
    filled=np.where(ok,D,0.)
    prefix=filled.cumsum(axis=1)-filled
    return np.where((n>=22)&ok,D-prefix/np.maximum(n,1),np.nan)


def check(a,b):
    np.testing.assert_array_equal(np.isnan(a),np.isnan(b))
    require((np.isfinite(a)|np.isnan(a)).all(),'INF')
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)
    return float(np.max(np.nan_to_num(abs(a-b))))


def make(data,axis,other=False):
    arr=[]
    fun=check_sixth if other else None
    for name in NAMES:
        bad=int(np.datetime64('2015-01-20').astype(int)) if name=='IRAO' else -1
        args=(*data[name],axis,bad)
        arr.append((fun.slots if other else slots)(*args))
    R=np.stack(arr,axis=-1)
    D=(fun.daily if other else daily)(R)
    C=(fun.causal if other else causal)(D)
    return R,D,C


def material():
    for path in [HERE/'SPEC6.md',HERE/'sync.py',HERE/'check_sixth.py',HERE/'test_sync.py',
                 HERE.parent/'waves_884/BARS.md',SOURCES,Path(parts522.__file__)]:
        ref.frozen(path)
    sources=pd.read_csv(SOURCES).set_index(['end','ticker'],verify_integrity=True)
    bank={}
    info={}
    for tag,end in ENDS.items():
        data={}
        for name in NAMES:
            row=sources.loc[(end,name)]
            bars=parts522.read(name,end)
            require(len(bars)==row.rows and parts522.digest(bars)==row.sha256,'HASH')
            tm=bars.timestamp
            require(tm.is_monotonic_increasing and tm.is_unique and not tm.isna().any(),'TIME')
            day=tm.to_numpy(dtype='datetime64[D]').astype(int)
            minute=((tm-tm.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
            ok=(minute>=600)&(minute<=1100)
            require((minute[ok]%10==0).all() and day[-1]<=int(np.datetime64(end).astype(int)),'GRID')
            close=bars.close.to_numpy(dtype=float)
            require(np.isfinite(close).all() and (close>0).all(),'PRICE')
            data[name]=(minute.astype(int),close,day)
        dates=np.unique(np.concatenate([v[2] for v in data.values()]))
        axis=dates[dates>=int(np.datetime64(START,'D').astype(int))]
        R,D,C=make(data,axis)
        B,E,F=make(data,axis,True)
        gap=max(check(R,B),check(D,E),check(C,F))
        require(C.shape==(5,len(axis),17) and R.shape==(len(axis),50,17),'SHAPES')
        half=len(axis)//2
        short={n:tuple(x[d<axis[half]] for x in (m,c,d)) for n,(m,c,d) in data.items()}
        fake={n:(m,np.where(d>=axis[half],c*(1.1+m/1500),c),d) for n,(m,c,d) in data.items()}
        for fun,standard in [(False,C),(True,F)]:
            check(standard[:,:half],make(short,axis[:half],fun)[2])
            check(standard[:,:half],make(fake,axis,fun)[2][:,:half])
        if tag!='full':
            past,cols,_=bank['full']
            np.testing.assert_array_equal(past,axis[:len(past)])
            check(cols,C[:,:len(past)])
        yr=axis.astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
        support={}
        for year in range(2015,int(end[:4])+1):
            subset=C[:,yr==year]
            available=np.all(np.isfinite(subset),axis=0)
            rank=int(np.linalg.matrix_rank(subset[:,available]))
            require(available.sum(0).min()>=22 and (year!=2015 or rank==5),'DAYS')
            support[str(year)]=dict(names=available.sum(0).tolist(),cells=int(available.sum()),
                                    total=available.size,rank=rank)
        bank[tag]=(axis,C,F)
        info[tag]=dict(years=support,gap=gap,days=len(axis))
    return bank,dict(inputs=ref.digest(SOURCES),coverage=info,quality=0)


if __name__=='__main__':
    _,result=material()
    file=HERE/'SUPPORT.json'
    if file.exists():
        require(json.loads(file.read_text())==result,'CHANGED')
    else:
        ref.store(file,result)
    print(result)

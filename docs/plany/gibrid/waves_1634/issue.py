"""Issue one card at a time in each independent process, with immutable parent clocks."""
import importlib
import os
from pathlib import Path
import numpy as np
from ..waves_884.experiment import compare,schedule
from .bank import restore,N
from . import first,second
DB=None
DATA=None


def get_modules(w):
    if w==1:
        return first,second
    return tuple(importlib.import_module('.'+kind+str(w),__package__) for kind in ('wave','verify'))


def init(cache):
    global DB,DATA
    DB=restore(Path(cache))
    DATA={}
    for key,x in DB.items():
        DATA[key]={name:v for name,v in x.items() if name not in ('book','y','v')}


def sliced(x,cut,poison):
    out={}
    for name,val in x.items():
        if not poison:
            out[name]=val[..., :cut,:] if val.ndim>1 else val[:cut]
        else:
            t=val.copy()
            if name in ('C','F'):
                t[:,cut:]=np.nan
            elif name=='s':
                t[cut:]+=1
            else:
                t[...,cut:,:]*=2.1 if name=='V' else .61
            out[name]=t
    return out


def predict(card):
    n,w,j,f=card
    primary,other=get_modules(w)
    result={}
    hist={}
    last={}
    for key,meta in schedule().items():
        axis=(meta['tag'],meta['h'])
        h=axis[1]
        history=hist.setdefault(axis,[])
        x=DATA[key]
        if history:
            assert last[axis]<meta['cut']
        assert len(history)==(int(str(meta['cut'])[:4])-2015)*4+(int(str(meta['cut'])[5:7])-1)//3
        a,c=primary.combine(x,h,j,f,history)
        b,k=other.combine(x,h,j,f,history)
        ea,er=compare(a,b,key)
        ec=float(np.max(abs(c-k)))
        assert c.shape==k.shape and ec<1e-9 and np.isfinite(c).all()
        assert a.shape==(len(x['s']),17)
        if not history:
            compare(a,x['J'] if h==22 else x['K'],'COLD')
        mid=len(a)//2
        for poison in (False,True):
            changed=sliced(x,mid,poison)
            for func,pred,coef in ((primary,a,c),(other,b,k)):
                # Current inputs cannot change any fitted coefficient. Recompute
                # all current features on a prefix and on poisoned future rows.
                base,z,m=func.design(changed,h,j,f)
                shadow=base*np.exp(z*coef[4+m*17+np.arange(17)])
                compare(shadow[:mid],pred[:mid],'PREFIX')
                if key in ['full_2016_1','T2019_2018_5','T2019_2018_22']:
                    out,cc=func.combine(changed,h,j,f,history)
                    compare(out[:mid],pred[:mid],'PREFIX_ALL')
                    assert abs(cc-coef).max()<1e-10
        result[key]=(a,b,dict(coef=c.tolist(),error=ec,delta=ea,relative=er,history=len(history)))
        if 'Q' in meta['block']:
            hist[axis].append((x,DB[key]['y']))
            last[axis]=meta['end']
    assert len(result)==54
    return result

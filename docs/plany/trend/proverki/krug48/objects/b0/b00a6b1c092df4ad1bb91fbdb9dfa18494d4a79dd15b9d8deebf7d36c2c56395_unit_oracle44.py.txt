"""Independent unit arithmetic: no production imports, prices or IO."""
import numpy as np

BOUNDARY=np.datetime64('2015-01-20','D')


def pair_ok(ticker,left,right,decision,include_current=False):
    left,right=np.broadcast_arrays(np.asarray(left,dtype='datetime64[D]'),
                                    np.asarray(right,dtype='datetime64[D]'))
    d=np.datetime64(decision,'D')
    known=right<=d if include_current else right<d
    good=~np.isnat(left)&~np.isnat(right)&(left<=right)&known
    return good&((left>=BOUNDARY)==(right>=BOUNDARY)) if ticker=='IRAO' else good


def phase_mask(base,days,ticker):
    days=np.asarray(days,dtype='datetime64[D]');allow=np.ones(len(base),bool)
    era=days>=BOUNDARY if ticker=='IRAO' else np.zeros(len(base),bool)
    for i,on in enumerate(base):
        if not on:
            blocked=False
            continue
        if i==0 or not base[i-1]:
            initial=era[i];blocked=False
        blocked=blocked or era[i]!=initial
        allow[i]=not blocked
    return allow


def used_wp_pairs(days,mask,decision,window=504,ticker='IRAO'):
    days=np.asarray(days,dtype='datetime64[D]')
    i=int(np.searchsorted(days,np.datetime64(decision,'D')))-1
    used=[j for j in range(max(0,i-window+1),i+1) if mask[j]]
    return all(j>0 and bool(pair_ok(ticker,days[j-1],days[j],decision)) for j in used)


def cash_legs(b,s,ticker='IRAO'):
    s=np.asarray(s,float)*(1 if b.cm is None else b.cm)
    p=np.r_[0.,s[:-1]];pp=np.r_[0.,0.,s[:-2]][:len(s)]
    if b.xc is not None:pp[1:]*=1-np.asarray(b.xc[:-1])
    result=[]
    for i in range(1,len(s)):
        if not bool(pair_ok(ticker,b.day[i-1],b.day[i],b.day[i],True)):
            for leg,exposure in [('close',p[i]),('next_gap',pp[i])]:
                if exposure!=0:
                    result.append((leg,i,float(exposure)))
    return result

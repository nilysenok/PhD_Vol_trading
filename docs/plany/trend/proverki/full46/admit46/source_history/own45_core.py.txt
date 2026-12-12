"""Independent candidate44C: own signals, shadow, two masks, phase and cash.
Reuses independently proved P38/P122 mathematics, no production helpers.
"""
import numpy as np
import pandas as pd
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']
BOUNDARY=np.datetime64('2015-01-20','D')


def key_of(b):return b.day.astype(int)*64+np.arange(len(b.c))-np.searchsorted(b.day,b.day)


def same_units(t,left,right):
    return np.ones(np.broadcast(left,right).shape,bool) if t!='IRAO' else ((np.asarray(left)<BOUNDARY)==(np.asarray(right)<BOUNDARY))


def original_states(mk):
    original={};multipliers={}
    idays,ic=mk.ref['idx'];good=ic>pd.Series(ic).rolling(100).mean().values
    for t in TICKERS:
        b=mk.bars['H4'][t];h=mk.bars['H1'][t]
        tr=np.r_[b.h[0]-b.l[0],np.maximum(b.h[1:]-b.l[1:],np.maximum(abs(b.h[1:]-b.c[:-1]),abs(b.l[1:]-b.c[:-1])))]
        atr=pd.Series(tr).rolling(40).mean().values
        up=np.zeros(len(b.c),bool);upper=(b.h[40]+b.l[40])/2+3*atr[40];lower=(b.h[40]+b.l[40])/2-3*atr[40]
        on=b.c[40]>upper;up[40]=on
        for i in range(41,len(b.c)):
            u=(b.h[i]+b.l[i])/2+3*atr[i];l=(b.h[i]+b.l[i])/2-3*atr[i]
            if u<upper or b.c[i-1]>upper:upper=u
            if l>lower or b.c[i-1]<lower:lower=l
            on=not(b.c[i]<lower) if on else b.c[i]>upper
            up[i]=on
        high=pd.Series(h.h).rolling(50).max().shift().values
        low=pd.Series(h.l).rolling(50).min().shift().values
        hs=np.zeros(len(h.c),bool);on=False
        for i in range(len(h.c)):
            on=not(h.c[i]<low[i]) if on else h.c[i]>high[i];hs[i]=on
        ownbar=np.arange(len(h.c))-np.searchsorted(h.day,h.day)
        ends=np.r_[np.flatnonzero(ownbar%4==0)[1:]-1,len(h.c)-1]
        channel=hs[ends]
        if len(channel)!=len(up):raise ValueError('H1→H4 membership mismatch')
        k=np.searchsorted(idays,b.day)-1;market=np.where(k>=0,good[np.maximum(k,0)],False)
        state=np.zeros(len(b.c),bool);mul=np.ones(len(b.c));on=False;weight=1.
        for i in range(len(b.c)):
            new=bool(up[i] or channel[i]) if on else bool(up[i] and channel[i])
            if new and not on:weight=1. if market[i] else .5
            on=new;state[i]=on;mul[i]=weight
        original[t]=state;multipliers[t]=mul
    return original,multipliers


def shadow_pairs(mk,original):
    out={}
    for t in TICKERS:
        b=mk.bars['H4'][t];db=mk.bars['D'][t]
        add=0. if db.div is None or db.rc is not None else db.div[1:]
        ret=np.r_[np.nan,(db.c[1:]+add)/db.c[:-1]-1]
        mask=np.zeros(len(db.c),bool);first=np.r_[True,b.day[1:]!=b.day[:-1]]
        ix=np.searchsorted(db.days,b.day[first]);mask[ix]=original[t][first]
        out[t]=(mask&np.isfinite(ret),ret>0)
    return out


def tail_values(db,t,window=63):
    valid=same_units(t,db.days[:-1],db.days[1:])
    loss=np.full(len(db.c)-1,np.nan)
    loss[valid]=np.maximum(0,-np.log(db.c[1:][valid]/db.c[:-1][valid]))
    value=np.full(len(db.c),np.nan)
    for i in range(window,len(db.c)):
        q=loss[i-window:i]
        if not np.isfinite(q).all():continue
        total=float(sum(q));value[i]=float(sum(sorted(q)[-3:])/total) if total>0 else 0.
    return value


def overlap_values(db,t,window):
    value=np.full(len(db.c),np.nan)
    if not (np.isfinite(db.h).all() and np.isfinite(db.l).all() and (db.l>0).all() and (db.h>=db.l).all()):
        raise ValueError('invalid independent OHLC')
    valid=same_units(t,db.days[:-1],db.days[1:])
    intersection=np.maximum(0,np.minimum(db.h[:-1],db.h[1:])-np.maximum(db.l[:-1],db.l[1:]))
    union=np.maximum(db.h[:-1],db.h[1:])-np.minimum(db.l[:-1],db.l[1:])
    ratio=np.ones(len(union));np.divide(intersection,union,out=ratio,where=union>0)
    ratio[~valid]=np.nan
    for k in range(window,len(db.c)):
        terms=ratio[k-window:k]
        if np.isfinite(terms).all():value[k]=float(np.mean(terms))
    return value


def quality_states(mk,original,window=63,threshold=.75,overlap_window=None,overlap_threshold=None):
    states={};counts={}
    for t in TICKERS:
        b=mk.bars['H4'][t];db=mk.bars['D'][t];base=original[t]
        value=tail_values(db,t,window);ov=overlap_values(db,t,overlap_window) if overlap_window else None;out=np.zeros(len(base),bool);admit=False;start=None
        rejected=0;unitblocked=0
        for i,on in enumerate(base):
            if not on:start=None;continue
            if i==0 or not base[i-1]:
                start=b.day[i];k=np.searchsorted(db.days,start,side='left')-1
                admit=k>=0 and np.isfinite(value[k]) and value[k]<=threshold and (ov is None or (np.isfinite(ov[k]) and ov[k]<=overlap_threshold))
                rejected+=not admit
            comparable=bool(same_units(t,start,b.day[i]))
            out[i]=admit and comparable;unitblocked+=not comparable
        states[t]=out;counts[t]={'rejected_episodes':int(rejected),'unit_blocked_bars':int(unitblocked)}
    return states,counts


def monthly(mk,shadow,wp_threshold=.50,top=3):
    first={}
    for d in mk.cal['D']:first.setdefault(d.astype('datetime64[M]'),d)
    rdays=mk.rate.index.values.astype('datetime64[D]');accum=np.cumsum(np.log1p(mk.rate.values/365))
    choices={};audit=[]
    for month,f in first.items():
        near=np.full(17,np.nan);momentum=near.copy();passes=np.zeros(17,bool)
        levelmask=np.ones(17,bool);wpunit=np.ones(17,bool)
        for j,t in enumerate(TICKERS):
            db=mk.bars['D'][t];i=np.searchsorted(db.days,f)-1
            if i>=125:near[j]=db.c[i]/max(db.c[i-125:i+1])
            if i>=63:
                momentum[j]=np.log(db.c[i]/db.c[i-63])
                a,z=np.searchsorted(rdays,[db.days[i-63],db.days[i]])
                passes[j]=db.c[i]/db.c[i-63]-1>np.expm1(accum[z]-accum[a])
            if t=='IRAO' and f>BOUNDARY:
                levelmask[j]=all(i<w-1 or bool(same_units(t,db.days[i-w+1],db.days[i])) for w in (126,64))
            eligible,up=shadow[t];lo=max(0,i-504+1);selected=np.flatnonzero(eligible[lo:i+1])+lo
            wpvalue=float(np.mean(up[selected])) if len(selected)>=20 else np.nan
            if len(selected)>=20:
                if (selected==0).any():raise ValueError('shadow used missing previous close')
                wpunit[j]=bool(np.all(same_units(t,db.days[selected-1],db.days[selected])))
            passes[j]&=np.isfinite(wpvalue) and wpvalue>=wp_threshold and wpunit[j] and levelmask[j]
        valid=np.isfinite(near)&np.isfinite(momentum)&levelmask;ids=np.flatnonzero(valid)
        score=np.full(17,-np.inf)
        for j in ids:
            score[j]=sum((sum(x[ids]<x[j])+(sum(x[ids]==x[j])-1)/2)/(len(ids)-1) if len(ids)>1 else .5 for x in (near,momentum))/2
        order=np.argsort(-score,kind='stable');order=order[np.isfinite(score[order])][:top]
        choices[month]=(order,passes)
        audit.append({'month':str(month),'level_invalid':list(np.array(TICKERS)[~levelmask]),
                      'wp_scalar_invalid':list(np.array(TICKERS)[~wpunit]),'selected':list(np.array(TICKERS)[order])})
    return choices,audit


def positions(mk,spec=(63,.75,None,None,.50,3)):
    original,mul=original_states(mk);shadow=shadow_pairs(mk,original)
    window,threshold,ow,oq,wp,top=spec
    states,counts=quality_states(mk,original,window,threshold,ow,oq);choices,review=monthly(mk,shadow,wp,top)
    keys={t:key_of(mk.bars['H4'][t]) for t in TICKERS};grid=np.unique(np.concatenate(list(keys.values())))
    months=(grid//64).astype('datetime64[D]').astype('datetime64[M]')
    index={t:np.searchsorted(keys[t],grid,side='right')-1 for t in TICKERS};pos=np.zeros((len(grid),17))
    for i,month in enumerate(months):
        order,ok=choices[month];held=[]
        for j in order:
            t=TICKERS[j];k=index[t][i]
            if k>=0 and ok[j] and states[t][k]:held.append(j)
        for j in held:pos[i,j]=min(17/len(held),8.5)*mul[TICKERS[j]][index[TICKERS[j]][i]]
    return pos,{'phase_counts':counts,'monthly_masks':review}


def reconstruct(mk,pos):
    keys={t:key_of(mk.bars['H4'][t]) for t in TICKERS};grid=np.unique(np.concatenate(list(keys.values())))
    dates=mk.cal['H4'];P=np.zeros((len(dates),17));G=P.copy();Gn=P.copy();C=P.copy();E=P.copy();M=np.zeros(P.shape,bool)
    if pos.shape!=(len(grid),17) or not np.isfinite(pos).all() or (pos<0).any():raise ValueError('invalid own weight grid')
    leverage=float(np.max(abs(pos).sum(axis=1))/17)
    if leverage>1+1e-12:raise ValueError('own leverage')
    for j,t in enumerate(TICKERS):
        b=mk.bars['H4'][t];s=pos[np.searchsorted(grid,keys[t]),j]
        if b.cm is not None:s=s*b.cm
        p=np.r_[0,s[:-1]];pp=np.r_[0,0,s[:-2]]
        if b.xc is not None:pp[1:]*=1-b.xc[:-1]
        cross=~same_units(t,b.day[:-1],b.day[1:])
        if np.any(cross&((p[1:]!=0)|(pp[1:]!=0))):raise ValueError('independent held money unit mismatch: '+t)
        c=b.c if b.rc is None else b.rc;o=b.o if b.ro is None else b.ro
        gross=p*np.r_[0,np.log(c[1:]/c[:-1])];gn=pp*np.r_[0,np.log(o[1:]/c[:-1])]+p*np.log(c/o)
        if b.div is not None:gross+=p*np.log1p(b.div/c);gn+=pp*np.log1p(b.div/o)
        cost=.0005*abs(p-np.r_[0,p[:-1]]);entry=np.r_[0,((p[1:]>0)&(p[:-1]==0))*p[1:]]
        for d in b.days:
            mask=b.day==d;ix=np.searchsorted(dates,d)
            P[ix,j]=np.mean(p[mask]);G[ix,j]=sum(gross[mask]);Gn[ix,j]=sum(gn[mask]);C[ix,j]=sum(cost[mask]);E[ix,j]=sum(entry[mask]);M[ix,j]=True
    return {'dates':dates,'P':P,'G':G,'Gn':Gn,'C':C,'E':E,'M':M,'weights':pos/17,'grid':grid,'leverage_max':leverage}

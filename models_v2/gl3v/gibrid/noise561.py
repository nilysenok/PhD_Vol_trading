"""K564 features only: reversals, gap retention and synchronous peer signs."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import bv558 as audit, krug549_551 as mem
from .krug513_515 import KEY, BREAK

BASE = ['log_scale','relative_day','on','fraction','count5','count22',
        'first_share','quadratic_concentration','regular_fraction']
EXTRA = {5:['quadruples','shared_gap','reversal','positive_gap','positive_reversal','uv','uf','vf'],
         22:['gap_sign','after_sign','after_energy','retention','gap_energy_fraction'],
         63:['donors','peak_sign','peer_sign','absolute_peer_sign','peak_energy','agreement','peak_position']}
X = {5:'shared_quote',22:'retained_gap',63:'synchronous_peak'}
OK = {k:f'ready{k}' for k in X}
FIELDS = BASE+[s for group in EXTRA.values() for s in group]+list(X.values())+list(OK.values())
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]
LOCAL = BASE[6:]+[s for group in EXTRA.values() for s in group]+list(X.values())+list(OK.values())


def intervals(bars):
    t=pd.DatetimeIndex(bars.timestamp);c=bars.close.to_numpy(float)
    if (t.hasnans or not t.is_monotonic_increasing or not t.is_unique
            or not np.isfinite(c).all() or (c<=0.).any()):
        raise ValueError('bars')
    return pd.DataFrame(dict(begin=t[:-1],end=t[1:],date=t[1:].normalize(),
        r=np.log(c[1:]/c[:-1]),regular=(t[1:]-t[:-1]==pd.Timedelta(minutes=10))&
        (t[1:].normalize()==t[:-1].normalize()),first=t[1:].normalize()!=t[:-1].normalize()))


def local(ticker,bars,raw):
    """Return daily features, selected peaks and exact donor intervals."""
    inc=intervals(bars)
    if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing:
        raise ValueError('daily dates')
    result=pd.DataFrame(0.,index=raw.index,columns=LOCAL)
    grouped={d:q for d,q in inc.groupby('date',sort=False)}
    peaks=[]
    for i,row in raw.iterrows():
        q=grouped.get(row.date)
        if q is None or q.empty:
            if row.rv!=0.:raise ValueError('A558 missing returns')
            continue
        r=q.r.to_numpy();sq=r*r;energy=float(row.rv)
        np.testing.assert_allclose(sq.sum(),energy,atol=1.e-14,rtol=1.e-10)
        regular=q.regular.to_numpy();first=bool(q['first'].iloc[0])
        fraction=row.jump/energy if energy>0. else 0.
        if energy>0.:
            result.loc[i,BASE[6:8]]=[sq[0]/energy if first else 0.,np.sum((sq/energy)**2)]
        result.loc[i,'regular_fraction']=regular.mean()
        if len(r)>=3:
            triples=np.lib.stride_tricks.sliding_window_view(r,3)
            valid=np.lib.stride_tricks.sliding_window_view(regular,3).all(axis=1)
            triples=triples[valid]
            norm=np.sum(triples*triples)/3.
            if len(triples) and norm>0.:
                x,y,z=triples.T
                d=np.sum((np.abs(x*y)+np.abs(y*z))/2.-np.abs(x*z))/norm
                a=-np.sum(x*y+y*z)/(2.*norm);u,v=max(d,0.),max(a,0.)
                result.loc[i,EXTRA[5]+[X[5],OK[5]]]=[len(triples),d,a,u,v,u*v,u*fraction,v*fraction,u*v*fraction,1.]
        if first and len(r)>=4 and regular[1:4].all():
            gap=r[0];after=r[1:4].sum();norm=gap*gap+after*after
            if norm>0.:
                h=2.*gap*after/norm
                result.loc[i,EXTRA[22]+[X[22],OK[22]]]=[
                    np.sign(gap),np.sign(after),after*after/energy,h,gap*gap/norm,h*gap*gap/energy,1.]
        positions=np.flatnonzero(regular)
        if len(positions):
            rank=int(np.argmax(np.abs(r[positions])));pos=positions[rank]
            if r[pos]!=0.:
                peaks.append(dict(index=i,ticker=ticker,date=row.date,begin=q.begin.iloc[pos],
                    end=q.end.iloc[pos],r=r[pos],energy=sq[pos]/energy,position=(rank+1)/len(positions)))
    donor=inc.loc[inc.regular,['begin','end','date','r']].assign(ticker=ticker)
    return result,pd.DataFrame(peaks,columns=['index','ticker','date','begin','end','r','energy','position']),donor


def synchronous(peaks,donors):
    """Linear grouping by exact interval; a zero-return donor still counts."""
    output=pd.DataFrame(0.,index=peaks.index,columns=EXTRA[63]+[X[63],OK[63]])
    eligible=donors.loc[~(donors.ticker.eq('IRAO')&donors.date.eq(BREAK))].copy()
    if eligible.duplicated(['ticker','begin','end']).any():
        raise ValueError('duplicate donor interval')
    eligible['sign']=np.sign(eligible.r)
    sums=eligible.groupby(['begin','end'])['sign'].agg(['sum','count'])
    for i,p in peaks.iterrows():
        if (p.begin,p.end) not in sums.index:continue
        total=sums.loc[(p.begin,p.end)]
        own=not (p.ticker=='IRAO' and p.date==BREAK)
        count=int(total['count'])-int(own)
        if count<2:continue
        sign=np.sign(p.r);s=(float(total['sum'])-sign*own)/count;l=sign*s
        output.loc[i]=[count/16.,sign,s,abs(s),p.energy,l,p.position,p.energy*l,1.]
    return output


def features(frame,daily):
    if (frame.duplicated(KEY).any() or not frame.index.equals(pd.RangeIndex(len(frame)))
            or not frame.index.equals(daily.index) or list(daily.columns)!=LOCAL):
        raise ValueError('feature keys')
    values=pd.DataFrame(np.nan,index=frame.index,columns=FIELDS)
    values.loc[:,[s for group in EXTRA.values() for s in group]+list(X.values())+list(OK.values())]=0.
    event=frame.jump.gt(0.).astype(float).mask(frame.ticker.eq('IRAO')&frame.date.eq(BREAK))
    fraction=np.divide(frame.jump,frame.rv,out=np.zeros(len(frame)),where=frame.rv.to_numpy()>0.)
    for _,g in frame.groupby('ticker'):
        if not g.date.is_monotonic_increasing:raise ValueError('personal order')
        if len(g)<=22:continue
        history=np.lib.stride_tricks.sliding_window_view(event.loc[g.index].to_numpy()[:-1],22)
        use=g.B.notna().to_numpy()[22:]
        ix=g.index[22:][use];prev=g.index[21:-1][use]
        if not len(ix):continue
        h=history[use];scale=frame.B.loc[ix].to_numpy();prior=frame.rv.loc[prev].to_numpy()
        if not (np.isfinite(h).all() and (scale>0.).all() and (prior>0.).all()):
            raise ValueError('broken or invalid B history')
        values.loc[ix,BASE[:6]]=np.column_stack([np.log(scale),np.log(prior/scale),h[:,-1],
            fraction[prev],h[:,-5:].mean(axis=1),h.mean(axis=1)])
        values.loc[ix,LOCAL]=daily.loc[prev,LOCAL].to_numpy()
    if not np.isfinite(values.loc[frame.B.notna()].to_numpy()).all():raise ValueError('query features')
    for k in X:
        if not values[OK[k]].isin([0.,1.]).all():raise ValueError('readiness')
        if values.loc[values[OK[k]].eq(0.),EXTRA[k]+[X[k]]].ne(0.).any().any():
            raise ValueError('unavailable signal')
    return values


@lru_cache(None)
def prepare(end):
    if end not in audit.ENDS:raise ValueError('unregistered prefix')
    raw=audit.matrix(end)
    refs=pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    daily=pd.DataFrame(0.,index=raw.index,columns=LOCAL);peaks=[];donors=[]
    for ticker,g in raw.groupby('ticker'):
        bars=audit.read(ticker,end);ref=refs.loc[(end,ticker)]
        if ref.source_sha!=audit.digest(g) or ref.sha256!=audit.digest(bars):raise ValueError('A558 changed')
        info,peak,donor=local(ticker,bars,g)
        daily.loc[g.index]=info;peaks.append(peak);donors.append(donor)
    peaks=pd.concat(peaks,ignore_index=True);donors=pd.concat(donors,ignore_index=True)
    if len(peaks):daily.loc[peaks['index'],EXTRA[63]+[X[63],OK[63]]]=synchronous(peaks,donors).to_numpy()
    x,z,_=mem.prepare(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    x=x.join(features(raw.assign(B=x.B),daily),validate='one_to_one')
    z=z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    target=raw[KEY+['rv','jump']].rename(columns={'date':'tp','rv':'observed'})
    z=z.merge(target,on=['ticker','tp'],how='left',validate='many_to_one')
    if not z.observed.eq(z.y).all():raise ValueError('Y')
    return x,z,None

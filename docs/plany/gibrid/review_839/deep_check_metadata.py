"""Independent rank/source/calendar checks on supplied arrays; no historical readers."""
from datetime import date,timedelta
import numpy as np


def rank_spectra(xI,xS,weight,delta_slice):
    root=np.sqrt(weight)[:,None];a=root*xI;d=root*xS[:,delta_slice]
    aug=np.column_stack((a,d));sa=np.linalg.svd(aug,compute_uv=False)
    assert len(sa) and np.isfinite(sa).all() and sa[0]>0
    tolerance=1.e-12*sa[0];u,si,vt=np.linalg.svd(a,full_matrices=False)
    inverse=np.zeros_like(si);inverse[si>tolerance]=1./si[si>tolerance]
    inv=np.einsum('ij,j,kj->ik',vt.T,inverse,u,optimize=False)
    projection=np.einsum('ij,jk->ik',inv,d,optimize=False)
    residual=d-np.einsum('ij,jk->ik',a,projection,optimize=False);sr=np.linalg.svd(residual,compute_uv=False)
    rank=int((sr>tolerance).sum())
    return dict(reference=float(sa[0]),tolerance=float(tolerance),rank=rank,
        required_rank=d.shape[1],passed=rank==d.shape[1],
        nuisance_rank=int((si>tolerance).sum()),augmented_rank=int((sa>tolerance).sum()),
        nuisance_singular_values=si,augmented_singular_values=sa,residual_singular_values=sr)


def weekly_states(origins,vintages):
    assert len(origins)==len(vintages)
    for s,v in zip(origins,vintages):
        day=date.fromisoformat(str(s));cut=day-timedelta(days=2)
        wanted=cut-timedelta(days=(cut.weekday()-4)%7)
        assert str(v)==str(wanted),'wrong exact required Friday state'
    return len(np.unique(vintages))


def target_calendar(private_dates,origins,h):
    assert h in (1,5,22)
    d=np.asarray(private_dates,dtype='datetime64[D]');s=np.asarray(origins,dtype='datetime64[D]')
    assert (d[1:]>d[:-1]).all()
    result=np.full(len(s),np.datetime64('NaT'),dtype='datetime64[D]')
    for i,origin in enumerate(s):
        pos=int(np.searchsorted(d,origin))
        if pos<len(d) and d[pos]==origin and pos+h<len(d):result[i]=d[pos+h]
    return result


def crossh_groups(events):
    """Events are supplied exact issuer/target identities, never chosen event windows."""
    groups={}
    for event in events:
        key=(event['branch'],event['ticker'],event['target'])
        groups.setdefault(key,[]).append(event)
    return {key:dict(horizons=tuple(sorted({e['h'] for e in members})),
        origins=tuple(sorted({e['origin'] for e in members})),rows=len(members))
        for key,members in groups.items()}


def self_test():
    rng=np.random.default_rng(83979);a=rng.normal(size=(100,6));q=rng.normal(size=(100,3))
    w=np.linspace(.1,2,100);s=np.column_stack((a,q))
    good=rank_spectra(a,s,w,slice(6,9));assert good['passed'] and good['rank']==3
    bad=rank_spectra(a,np.column_stack((a,a[:,:3])),w,slice(6,9))
    assert not bad['passed'] and bad['rank']==0
    # An anchored reference scale must not normalize tiny residuals into full rank.
    almost=rank_spectra(a,np.column_stack((a,a[:,:3]+1.e-15*q)),w,slice(6,9))
    assert almost['rank']==0
    dates=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-03-01'))
    events=[]
    for h in (1,5,22):
        origin=dates[30-h];target=target_calendar(dates,[origin],h)[0]
        assert target==dates[30]
        events.append(dict(branch='synthetic',ticker='A',h=h,origin=str(origin),target=str(target)))
    group=crossh_groups(events)[('synthetic','A',str(dates[30]))]
    assert group['horizons']==(1,5,22) and len(group['origins'])==3
    assert weekly_states(['2015-01-05','2015-01-06'],['2015-01-02','2015-01-02'])==1
    try:weekly_states(['2015-01-05'],['2014-12-26'])
    except AssertionError:pass
    else:raise AssertionError('older collected Friday was carried')
    return dict(anchored_rank=True,duplicate_rank_failure=True,near_duplicate_not_rescaled=True,
        crossh_private_target_identity=True,exact_weekly_state=True)


def training_designs(a):
    from .deep_check_parameters import helmert
    active=np.flatnonzero(a['active']);m=len(active);take=np.flatnonzero(a['selected'])
    assert m>=9
    index=a['train_i'][take];c=a['train_c'][take];q=a['train_q'][take];z=a['train_z'][take]
    h=helmert(m);aa=3*m;kk=aa+m-1;dd=kk+3*(m-1);ss=dd+2*(m-1)
    xI=np.zeros((len(take),dd+6));xS=np.zeros((len(take),ss+6))
    for row,i in enumerate(index):
        local=int(np.flatnonzero(active==i)[0]);cc=c[row]-a['nu'][i];qq=(q[row]-a['mu'][i])/2.
        for x,start in ((xI,dd),(xS,ss)):
            x[row,3*local:3*local+3]=z[row]
            x[row,aa:kk]=h[local]
            x[row,kk:dd]=np.outer(h[local],cc).ravel()
            x[row,start:]=np.r_[1.,c[row],q[row]]
        xS[row,dd:ss]=np.outer(h[local],qq).ravel()
    return xI,xS,a['weights'][take],slice(dd,ss)

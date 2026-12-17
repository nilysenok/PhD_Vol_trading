"""Independent fixed forecasts: literal losses, profiles, cap/refit accounting."""
from hashlib import sha256
from math import fsum,log,expm1,factorial
import numpy as np
CONTRASTS=(('SL',2,1),('SK',2,3),('LA',1,0),('ALJ',0,None),('LLJ',1,None),('SLJ',2,None),('KLJ',3,None))


def components(a,h):
    policy=str(h['head_policy']);shape=a['query_LJ'].shape
    if policy!='FULL':return dict(policy=policy,fitted_LS=False,SL=None,LA=None,SK=None)
    active=set(a['active'].tolist());out={label:{k:np.zeros(shape) for k in ('private','common','calendar','level','shape','raw_total','cap_residual','actual')} for label in ('SL','LA')}
    out['SK']={k:np.zeros(shape) for k in ('shape','base','actual')}
    for t,i in zip(*np.where(h['query_ready'])):
        z,c,q,u=a['query_z'][t,i],a['query_C'][t],a['query_level'][t],a['query_u'][t]
        eta={}
        for rule in 'ALS':
            b=h[rule+'_shared'];eta[rule]=(fsum(z*h[rule+'_private'][i]) if i in active else 0)+b[0]+fsum(c*b[1:5])
            if rule!='A':eta[rule]+=fsum(q*b[5:20])
            if rule=='S':eta[rule]+=b[20]*u
        for label,cr,br in (('SL','S','L'),('LA','L','A')):
            cs,bs=h[cr+'_shared'],h[br+'_shared']
            terms=dict(private=fsum(z*(h[cr+'_private'][i]-h[br+'_private'][i])) if i in active else 0.,common=cs[0]-bs[0],calendar=fsum(c*(cs[1:5]-bs[1:5])),
                level=fsum(q*(cs[5:20]-(bs[5:20] if br!='A' else np.zeros(15)))),shape=cs[20]*u if cr=='S' else 0.)
            total=sum(terms.values());actual=np.clip(eta[cr],-.5,.5)-np.clip(eta[br],-.5,.5)
            terms.update(raw_total=total,actual=actual,cap_residual=actual-total)
            for k,v in terms.items():out[label][k][t,i]=v
        delta=h['S_shared'][20]*u;base=eta['S']-delta
        for k,v in dict(shape=delta,base=base,actual=np.clip(eta['S'],-.5,.5)-np.clip(base,-.5,.5)).items():out['SK'][k][t,i]=v
    return dict(out,policy=policy,fitted_LS=True)


def profiles(y,f,g,w,ok,groups,cells):
    out=[]
    for key in np.unique(groups[ok]):
        at=ok&(groups==key);ww=w[at];W=float(ww.sum());A=fsum(ww*y[at]/f[at]);B=fsum(ww*y[at]/g[at]);z=log(A/B)
        out.append(dict(group=str(key),n=int(at.sum()),W=W,ordinary=float(cells['ordinary_delta'][at].sum()),profile=W*z+fsum(ww*cells['logratio'][at]),scale=A-B-W*z,
            linear_gain=float(cells['linear_gain'][at].sum()),convex_cost=float(cells['convex_cost'][at].sum())))
    return out


def concentration(rows):
    order=sorted(rows,key=lambda r:(r['ordinary'],r['group']));total=-sum(r['ordinary'] for r in rows)
    return dict(n=len(rows),total_gain=total,removed=[dict(k=k,n_removed=min(k,len(rows)),groups=[r['group'] for r in order[:k]],remaining_gain=total+sum(r['ordinary'] for r in order[:k])) for k in (1,5)])


def analyze(a,h,y,v):
    ok=np.isfinite(y)&(y>0);assert ok.sum(0).min()>0
    w=np.broadcast_to(1./(17*ok.sum(0)),y.shape).copy();s=np.broadcast_to(a['s'][:,None],y.shape)
    source=np.array([str(d)+'|'+sha256(str(version).encode()).hexdigest() if known else 'UNKNOWN_SOURCE' for d,version,known in zip(a['query_source_date'],a['query_source_snapshot_versions'],a['query_source_known'])])
    identities={key:dict(observation_date=str(d),snapshot_versions=str(version)) for key,d,version,known in zip(source,a['query_source_date'],a['query_source_snapshot_versions'],a['query_source_known']) if known}
    known=a['query_source_known'];src=dict(identities=identities,unique_observation_dates=len(np.unique(a['query_source_date'][known])),unique_exact_ratios=len(set(a['query_source_ratio'][known].tolist())),known_origins=int(known.sum()),unknown_origins=int((~known).sum()),statistical_independence_claimed=False)
    groups=dict(origin=s,target_date=v,origin_month=s.astype('datetime64[M]'),target_month=v.astype('datetime64[M]'),name=np.broadcast_to(a['names'],y.shape),source_update=np.broadcast_to(source[:,None],y.shape))
    comp=components(a,h);contrasts={}
    for label,ci,bi in CONTRASTS:
        f=h['forecasts'][ci];g=a['query_LJ'] if bi is None else h['forecasts'][bi]
        b=np.zeros(y.shape);rho=np.zeros(y.shape);b[ok]=np.log(f[ok]/g[ok]);rho[ok]=y[ok]/g[ok]
        rem=np.array([fsum((-x)**n/factorial(n) for n in range(2,11)) if abs(x)<=.01 else expm1(-x)+x for x in b.ravel()]).reshape(b.shape)
        linear=w*(rho-1)*b;cost=w*rho*rem;delta=cost-linear
        cells=dict(logratio=b,rho=rho,linear_gain=linear,convex_cost=cost,ordinary_delta=delta,gain=-delta)
        prof={name:profiles(y,f,g,w,ok,values,cells) for name,values in groups.items()};up=ok&(b>0)&(rho<=1)
        r=dict(cells=cells,profiles=prof,concentration={k:concentration(prof[k]) for k in ('origin','target_date')},upward_correction_when_Y_le_control=dict(count=int(up.sum()),original_weight=float(w[up].sum()),ordinary_harm=float(delta[up].sum()),upward_original_weight=float(w[ok&(b>0)].sum()),interpretation='Literal subset; not all costly upward overshoots or a conditional probability'))
        if label in ('SL','LA') and comp['fitted_LS']:
            r['linear_component_gain']={key:np.where(ok,w*(rho-1)*comp[label][key],0.) for key in ('private','common','calendar','level','shape','cap_residual')}
        r['target_event_records']=[dict(branch=str(a['tag']),name=str(a['names'][i]),target_date=str(v[t,i]),origin=str(a['s'][t]),h=int(a['h']),gain=float(-delta[t,i])) for t,i in zip(*np.where(ok))]
        r['source_update_records']=[dict(branch=str(a['tag']),source_id=source[t],origin=str(a['s'][t]),h=int(a['h']),names=int(ok[t].sum())) for t in range(len(y)) if source[t]!='UNKNOWN_SOURCE']
        contrasts[label]=r
    return dict(contrasts=contrasts,components=comp,source=src,original_mask=ok,original_weights=w,extra_fits=0,new_forecasts=0,admission_gate_changed=False,actual_source_reader=False)

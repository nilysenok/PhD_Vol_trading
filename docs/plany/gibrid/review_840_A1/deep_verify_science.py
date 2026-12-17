"""Independent source/stationary/head diagnostics, no file readers."""
import math
import numpy as np
from .deep_verify_losses import close


def rowdot(x,b):return np.array([math.fsum(float(a)*float(z) for a,z in zip(row,b)) for row in x])


def source(out,q):
    if not bool(q['process_ready']):return
    kernel={k[len('process_kernel_'):]:v for k,v in q.items() if k.startswith('process_kernel_')}
    audit=out['stationary'];p,r=kernel['p'],kernel['r'];v=[];levels=[]
    close(audit['p'],p);close(audit['r'],r);np.testing.assert_array_equal(p[1],p[2])
    for j in range(3):
        A=p[j].T-np.eye(22);A[-1]=1;rhs=np.zeros(22);rhs[-1]=1
        own=np.linalg.solve(A,rhs);assert own.min()>0
        law=np.einsum('i,ij->j',own,p[j],optimize=False)
        close(law,own,1e-10);close(audit['v'][j],own)
        for k,a in dict(residual=float(abs(law-own).max()),minimum=float(own.min()),total=float(own.sum())).items():close(audit['checks'][j][k],a)
        v.append(own);levels.append(math.fsum(own*r[j].sum(1)))
    close(audit['level'],levels)
    positive=np.isfinite(q['process_ell'])&(q['process_ell']>0)
    np.testing.assert_array_equal(out['physical_stationary_levels']['names'],q['names'][positive])
    close(out['physical_stationary_levels']['levels'],q['process_ell'][positive,None]*levels)
    for row in audit['transitions']:
        j='CHS'.index(row['rule']);state=row['regime']*11+row['age']-1
        stay=row['regime']*11+min(row['age'],10);flip=(1-row['regime'])*11
        for k,a in dict(occupation=v[j][state],stay=p[j,state,stay],hazard=p[j,state,flip],
            reward=r[j,state].sum(),stationary_reward=v[j][state]*r[j,state].sum()).items():close(row[k],a)
    ready=q['query_ready'];m=int(ready.sum())
    if not m:return
    actual=out['mixing'];states=q['query_state'][ready];ell=np.broadcast_to(q['process_ell'],ready.shape)[ready]
    day=(q['s'].astype('datetime64[D]').astype(np.int64)+3)%7
    pi=np.broadcast_to(q['process_pi'].T[day],ready.shape)[ready]
    close(actual['presence_pi'],pi);index=states[:,0]*11+states[:,1]-1
    h=int(q['h']);dist=[];finite=[]
    for j in range(3):
        power=np.eye(22)
        for _ in range(h-1):power=np.einsum('ij,jk->ik',power,p[j],optimize=False)
        nextpower=np.einsum('ij,jk->ik',power,p[j],optimize=False)
        law=(1-pi[:,None])*power[index]+pi[:,None]*nextpower[index]
        close(np.asarray(actual['terminal_distribution'])[:,j],law)
        close(np.asarray(actual['terminal_TV'])[:,j],abs(law-v[j]).sum(1)/2)
        finite.append(ell*np.einsum('ni,i->n',law,r[j].sum(1),optimize=False))
    finite=np.array(finite).T;limit=ell[:,None]*np.array(levels)
    close(actual['issued_formula'],finite);close(finite,q['query_mu'][ready])
    close(actual['stationary_level'],limit)
    close(actual['relative_reward_residual'],(finite-limit)/limit)


def components(out,q,h):
    ready=q['query_ready'];policy=str(h['head_policy'])
    if policy!='FULL':
        assert policy in ('COLD_LJ','C_ONLY')
        np.testing.assert_array_equal(h['forecasts'][1],h['forecasts'][2])
        np.testing.assert_array_equal(h['forecasts'][2],h['forecasts'][3])
        close(out['components']['actual'],0);return
    x=q['query_x'][ready];index=np.broadcast_to(np.arange(17),ready.shape)[ready]
    sp,ss,hp,hs=(h[k] for k in ('S_private','S_shared','H_private','H_shared'))
    z=np.array(out['stationary']['level']);l=np.broadcast_to(np.tanh(np.log(z[1:]/z[:-1])),x[:,1:].shape)
    d=x[:,1:]-l;base=sp[index]+ss[0]+rowdot(x[:,:2],ss[1:3])
    level=np.clip(base+ss[3]*l[:,1],-.5,.5)-np.clip(base,-.5,.5)
    residue=np.clip(base+ss[3]*x[:,2],-.5,.5)-np.clip(base+ss[3]*l[:,1],-.5,.5)
    comp=out['components']
    for k,a in dict(base=base,stationary=level,residual=residue,actual=level+residue,
        gamma_H_stationary=ss[2]*l[:,0],gamma_H_residual=ss[2]*d[:,0],
        gamma_S_stationary=ss[3]*l[:,1],gamma_S_residual=ss[3]*d[:,1],
        uncapped_stationary=ss[3]*l[:,1],uncapped_residual=ss[3]*d[:,1]).items():close(comp[k],a)
    rawh=hp[index]+hs[0]+rowdot(x[:,:2],hs[1:]);raws=sp[index]+ss[0]+rowdot(x,ss[1:])
    parts=dict(private=sp[index]-hp[index],common=np.full(len(x),ss[0]-hs[0]),
        gamma_C_change=x[:,0]*(ss[1]-hs[1]),gamma_H_change=x[:,1]*(ss[2]-hs[2]),gamma_S=x[:,2]*ss[3])
    total=sum(parts.values());actual=np.clip(raws,-.5,.5)-np.clip(rawh,-.5,.5)
    parts.update(raw_total=total,cap_residual=actual-total,actual=actual)
    for k,a in parts.items():close(out['refit_components'][k],a)

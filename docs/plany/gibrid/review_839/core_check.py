"""Independent pure839 121/153 design/Decimal solve/mpmath certificate/rank/query audit."""
from pathlib import Path
import sys,json
import numpy as np
import mpmath as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import core839 as main,codec839 as codec
from precision import solve_reference,evaluate,DIGITS
OUT=Path(__file__).resolve().parent
rng=np.random.default_rng(108399);m=17;n=24;idx=np.repeat(np.arange(m),n);s=np.concatenate([np.arange(n)+j for j in range(m)])
z=rng.uniform(-1,1,(len(idx),3));c=np.column_stack([s/100,(1+np.sin(s/4))/2,(1+np.cos(s/7))/2]);q=np.column_stack([np.tanh(np.sin(s/8)),np.tanh(np.cos(s/11))])
active=np.ones(17,bool);rows=np.arange(m)[:,None];col=np.arange(1,m)[None,:]
H=np.where(rows<col,1.,np.where(rows==col,-col,0.))/np.sqrt(col*(col+1))
mu=np.array([q[idx==j].mean(0) for j in range(m)]);nu=np.array([c[idx==j].mean(0) for j in range(m)])
a=3*m;k=a+m-1;d=k+3*(m-1);records=[]
for head in ('I','S'):
    spec=main.design(idx,s,z,c,q,active,head);shared=d+(2*(m-1) if head=='S' else 0)
    X=np.zeros((len(idx),shared+6))
    for t,j in enumerate(idx):
        X[t,3*j:3*j+3]=z[t];X[t,a:k]=H[j];X[t,k:d]=np.outer(H[j],c[t]-nu[j]).ravel()
        if head=='S':X[t,d:shared]=np.outer(H[j],(q[t]-mu[j])/2).ravel()
    X[:,shared:]=np.column_stack([np.ones(len(idx)),c,q]);w=np.full(len(idx),len(np.unique(s))/(17*n));pen=np.r_[np.full(shared,22/17),np.full(6,22.)]
    np.testing.assert_array_equal(X,spec['x']);np.testing.assert_array_equal(w,spec['weights']);np.testing.assert_array_equal(pen,spec['pen'])
    for label,rho in [('nominal',rng.lognormal(0,.3,len(idx))),('heavy',np.r_[1.e6,np.full(len(idx)-1,1.e-8)])]:
        beta,certificate=main.solve(X,rho,w,pen);reference,problem,own_norm=solve_reference(X,rho,w,pen)
        raw,g,wt=evaluate(problem,beta);norm=float(max(abs(v) for v in g));assert norm<=1.e-11
        with mp.workdps(DIGITS):
            difference=max(abs(mp.mpf(str(v))-r) for v,r in zip(beta,reference))
        assert float(difference)<=1.e-11,(head,label,difference)
        np.testing.assert_allclose(float(raw),certificate['raw'],atol=1.e-11,rtol=1.e-11)
        np.testing.assert_allclose(norm,certificate['gradient_inf'],atol=1.e-18,rtol=1.e-10)
        decoded=codec.decode(codec.encode(beta));np.testing.assert_array_equal(decoded,beta)
        _,decoded_g,_=evaluate(problem,decoded);assert float(max(abs(v) for v in decoded_g))==norm
        params=main.unpack(decoded,spec)
        for key in ('intercept','calendar','delta'):np.testing.assert_allclose(params[key].sum(0),0,atol=1.e-12)
        query_z=rng.uniform(-1,1,(3,17,3));query_z[0,0]=np.nan;query_c=c[:3];query_q=q[:3];parent=np.ones((3,17));valid=np.ones_like(parent,bool);known=np.array([1,1,0],bool);q0=np.array([.1,-.2])
        f,meta=main.predict(params,active,parent,query_z,query_c,query_q,q0,known,valid,valid)
        rawref=np.full_like(meta['uncapped'],np.nan);bf=np.asarray([float(v) for v in reference])
        personal=bf[:a].reshape(m,3);inter=H@bf[a:k];calendar=(H@bf[k:d].reshape(m-1,3));delta=(H@bf[d:shared].reshape(m-1,2)) if head=='S' else np.zeros((m,2));gamma=bf[shared:]
        for t in range(3):
            for j in np.flatnonzero(meta['eligible'][t]):
                for state,qq in enumerate([query_q[t],q0]):
                    rawref[state,t,j]=np.sum(np.r_[1.,query_c[t],query_q[t]]*gamma)+np.sum(query_z[t,j]*personal[j])+inter[j]+np.sum((query_c[t]-nu[j])*calendar[j])+np.sum((qq-mu[j])*delta[j])/2
        np.testing.assert_allclose(rawref,meta['uncapped'],atol=1.e-11,rtol=1.e-11,equal_nan=True)
        issued=np.ones_like(f);take=meta['eligible'];issued[:,take]=np.exp(np.clip(rawref[:,take],-.5,.5))
        err=abs(issued-f);assert err.max()<=1.e-11 and (err/f).max()<=1.e-11
        records.append(dict(head=head,dimension=X.shape[1],case=label,primary_gradient=norm,independent_gradient=own_norm,max_beta_error=float(difference),max_forecast_error=float(err.max())))
        print('PASS',head,X.shape[1],label,flush=True)
try:main.design(idx,s,z,c,q,active,'C')
except ValueError:pass
else:raise AssertionError('C refit accepted')
matched=main.design(idx,s,z,c,q,active,'I');full=main.design(idx,s,z,c,q,active,'S');assert main.rank_gate(matched,full)['passed']
bad=2*c[:,:2]-1;assert main.rank_gate(main.design(idx,s,z,c,bad,active,'I'),main.design(idx,s,z,c,bad,active,'S'))['rank']==0
report=dict(passed=True,pure_only=True,historical_values_read=False,optimizer_scope='synthetic only',independent_precision='mpmath55',records=records)
(OUT/'core_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS independent121/153 Decimal40 vs root/mpmath55, rank, codec and private-only K')

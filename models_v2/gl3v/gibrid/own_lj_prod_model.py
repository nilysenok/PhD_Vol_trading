"""Frozen own-LJ model snapshot, usable only with caller-provided past raw data."""
import numpy as np
from . import own_lj_core as old
from .own_lj_prod_state import AnnualState


class FrozenLJ:
    def __init__(self,branch,prefix,bank,cut):
        self.branch=branch;self.names=bank.names;self.cut=np.datetime64(cut,'D')
        if branch!=bank.branch:raise ValueError('branch state mixing')
        self.state=AnnualState(prefix,self.names,self.cut)
        self.level={};self.contrast={}
        for h in old.H:
            _,rows,ready=old.level.eligible(bank.history16[h],self.cut)
            if ready is None:self.level[h]=None
            else:
                ids,center,x,data=ready
                coefs={key:old.fit.solve(np.ascontiguousarray(x[:,:,:old.level.WIDTH[key]]),
                                        data[:,:,0],'J')[0] for key in ('O','R','T0')}
                self.level[h]=(ids,center,coefs)
            _,rows,ready=old.contrast.eligible(bank.history19[h],self.cut)
            if ready is None:self.contrast[h]=None
            else:
                ids,mu,scale,x,rho=ready
                beta=old.fit.solve(np.ascontiguousarray(x[:,:,old.contrast.SETS['L']]),rho,'J')[0]
                self.contrast[h]=(ids,mu,scale,beta)

    def issue(self,prefix,origin,originblock):
        s=np.array([np.datetime64(origin,'D')])
        xp=self.state.advance(prefix,s[0])
        b=old.p.query(prefix,s,list(self.names))['B']
        hist=old.grid.history(prefix,list(self.names),s)
        z19,codes=old.contrast.build(prefix,list(self.names),s,hist[-1].sum(-1)>=9)
        ok19=codes[:,:,30]==1
        results=[]
        for k,h in enumerate(old.H):
            z16,ok16=old.level.transform(hist,b,xp[:,:,k])
            pred={name:xp[:,:,k].copy() for name in ('XP','O','R','T0')}
            if self.level[h] is not None:
                ids,center,coefs=self.level[h]
                for name,beta in coefs.items():
                    design=(z16[:,ids]-center)[:,:,:old.level.WIDTH[name]]
                    shift=np.zeros_like(b)
                    shift[:,ids]=np.einsum('tip,ip->ti',design,beta)
                    shift[~ok16]=0.
                    pred[name]*=np.exp(shift)
            shift=np.zeros_like(b)
            if self.contrast[h] is not None:
                ids,mu,scale,beta=self.contrast[h]
                z=old.contrast.normalize(z19[:,ids],mu,scale).clip(-1,1)
                shift[:,ids]=np.einsum('tip,ip->ti',z[:,:,old.contrast.SETS['L']],beta)
                shift[~ok19]=0.
            if not all((np.isfinite(x)&(x>0)).all() for x in pred.values()):
                raise ValueError('positive parental forecasts')
            lj=pred['T0']*np.exp(shift)
            if not (np.isfinite(lj)&(lj>0)).all():raise ValueError('positive forecast')
            results.append(dict(branch=np.array(self.branch),names=np.array(self.names),s=s,
                h=np.array(h),model_cut=np.array(self.cut),state_parameter_cut=np.array(self.cut),
                originblock=np.array(originblock),B=b,L_J=lj,z16=z16,z19=z19,
                ready16=ok16,ready19=ok19,**pred))
        return results

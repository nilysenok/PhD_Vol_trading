"""One exact coefficient artifact per name/cut, ledger stores only its reference."""
from fractions import Fraction as Q
import hashlib,json
from export18 import metric

def record(f):
    a=dict(N=f.n,n_dates=f.dates,n_zero_Y=f.n_zero,last_s=f.last_s,last_tp=f.last_tp,
           train_keys_sha256=f.keys_sha,ready=f.ready,reason=''if f.ready else'cold_n_lt22')
    vals={}
    if f.ready:
        vals=dict(C_train=f.C,qbar=f.qbar,zbar=f.avg[3],Varb=f.varb,Varz=f.varz)
        vals.update({'xbar'+str(i):f.avg[i]for i in range(3)})
        for prefix,seq in [('beta0_',f.beta0),('betaR_',f.betaR),('betaJ_',f.betaJ),('gamma_',f.gamma)]:vals.update({prefix+str(i):v for i,v in enumerate(seq)})
    else:
        names=['C_train','qbar','zbar','Varb','Varz']+['xbar'+str(i)for i in range(3)]
        names += [p+str(i)for p,n in [('beta0_',2),('betaR_',3),('betaJ_',4),('gamma_',3)]for i in range(n)]
        vals={k:None for k in names}
    for k,v in vals.items():
        a[k+'_num']=v.numerator if v is not None else None;a[k+'_den']=v.denominator if v is not None else None
    a['ranks']=f.ranks
    for i,k in enumerate(('rank0','rankR','rankJ','rankOLS')):a[k]=f.ranks[i]if f.ready else None
    a['moments_sha256']=f.moments_sha;a['normal_errors']=f.normal_errors
    canon=json.dumps(a,default=lambda q:[q.numerator,q.denominator],sort_keys=True,separators=(',',':'))
    return a,hashlib.sha256(canon.encode()).hexdigest()

"""Query-only algebraic control on exported primary coefficients, not a refit.
Does not replace the independently reconstructed chain or evaluate any outcome.
"""
from fractions import Fraction as Q
import struct
from compare_forecasts import author
from compare_util import rational,flag
from model import log64,dot
from numeric import binary
from storage import HERE,write


def same_float(x,text):return struct.pack('<d',float(x))==struct.pack('<d',float(text))

def run():
    if not(HERE/'own_eval_balanced/SCORED.jsonl.gz').exists():raise PermissionError('own complete seal')
    cf={}
    for r in author('coefficients'):
        k=r['branch'],r['block'],r['ticker']
        cf[k]=None if not flag(r['ready'])else dict(C=rational(r,'C'),qbar=rational(r,'qbar'),bbar=rational(r,'bbar'),
            xbar=[rational(r,'xbar'+str(i))for i in range(2)],
            beta0=[rational(r,'beta0_'+str(i))for i in range(2)],
            beta1=[rational(r,'beta1_'+str(i))for i in range(3)],
            gamma=[rational(r,'gamma'+str(i))for i in range(2)],var=rational(r,'var_b'))
    n=logs=means=identity=0;bad=[]
    for r in author('forecasts'):
        k=r['branch'],r['block'],r['ticker'];p=cf[k]
        B,XP,T=(binary(float(r[a]))for a in ('B','XP','T'))
        b=log64(T/XP);logs+=1
        if not same_float(b,r['b']):bad.append(dict(key=k,s=r['s'],field='rounded_b'))
        if p is None:mu=[float(B)]*3
        else:
            x=[log64(B/p['C']),log64(XP/B)];logs+=2
            for i in range(2):
                if not same_float(x[i],r['x'+str(i)]):bad.append(dict(key=k,s=r['s'],field='rounded_x'+str(i)))
            dx=[x[i]-p['xbar'][i]for i in range(2)]
            bhat=p['bbar']+dot(dx,p['gamma']);eta=b-bhat
            if bhat!=rational(r,'bhat'):bad.append(dict(key=k,s=r['s'],field='exact_bhat'))
            if eta!=rational(r,'eta'):bad.append(dict(key=k,s=r['s'],field='exact_eta'))
            z0=p['qbar']+dot(dx,p['beta0'])
            z1=p['qbar']+dot([*dx,b-p['bbar']],p['beta1'])
            zE=p['qbar']+dot([*dx,bhat-p['bbar']],p['beta1'])
            assert z1-zE==p['beta1'][2]*eta;identity+=1
            if not(flag(r['ready_T'])and p['var']>0):z1=zE=z0
            mu=[float(B*max(Q(0),z))for z in (z0,z1,zE)]
        for i,name in enumerate(('mu0','mu1','muE')):
            means+=1
            if not same_float(mu[i],r[name]):bad.append(dict(key=k,s=r['s'],field='exact_rounded_'+name,expected=mu[i],actual=r[name]))
        n+=1
    result=dict(queries=n,rounded_log_checks=logs,rounded_mu_checks=means,exact_identities=identity,
        independent_fit_replaced=False,source='primary fixed coefficients, query-only control authorized after independent seal',issues=len(bad))
    write(HERE/'MU_PROOF_ISSUES_INITIAL.jsonl.gz',bad);write(HERE/'MU_PROOF_RESULT_INITIAL.jsonl.gz',[result])
    print(result,flush=True)
    if bad:raise AssertionError('mu proof '+str(len(bad)))

if __name__=='__main__':run()

"""Independent canonical Decimal/Helmert component reconstruction; pure payload argument."""
from decimal import Decimal
import math
import numpy as np


def helmert(m):
    h=np.zeros((m,max(0,m-1)))
    for col in range(m-1):
        n=col+1;denominator=math.sqrt(n*(n+1))
        for row in range(n):h[row,col]=1/denominator
        h[n,col]=-n/denominator
    return h


def parameters(a,rule):
    source=str(a['parameter_source'][0 if rule=='I' else 1])
    if source=='COLD':return None
    assert source in ('I','S')
    text=a[source+'_beta_decimal'];assert text.dtype.kind=='U'
    assert int(a[source+'_beta_decimal_precision'])==40
    values=[]
    for token in text:
        d=Decimal(str(token));assert d.is_finite() and len(d.as_tuple().digits)<=40
        assert format(d,'E')==str(token)
        values.append(float(d))
    beta=np.array(values);ids=a['ids_'+source];m=len(ids)
    H=helmert(m);np.testing.assert_allclose(H,a['helmert'],atol=1.e-15,rtol=0)
    aa=3*m;kk=aa+m-1;dd=kk+3*(m-1);ss=dd+(2*(m-1) if source=='S' else 0)
    np.testing.assert_array_equal(a['offsets_'+source],[aa,kk,dd,ss])
    assert len(beta)==ss+6
    out=dict(kge=np.zeros((17,3)),intercept=np.zeros(17),calendar=np.zeros((17,3)),
        source=np.zeros((17,2)),shared=beta[ss:],mu=a['mu'],nu=a['nu'])
    out['kge'][ids]=beta[:aa].reshape(m,3)
    out['intercept'][ids]=np.einsum('ij,j->i',H,beta[aa:kk],optimize=False)
    out['calendar'][ids]=np.einsum('ij,jk->ik',H,beta[kk:dd].reshape(m-1,3),optimize=False)
    if source=='S':out['source'][ids]=np.einsum('ij,jk->ik',H,beta[dd:ss].reshape(m-1,2),optimize=False)
    for key in ('intercept','calendar','source'):
        np.testing.assert_allclose(out[key].sum(0),0.,atol=2.e-12,rtol=0)
    return out


def components(a,rule):
    fields={key:np.zeros_like(a['query_LJ']) for key in ('shared','kge','intercept','calendar','source')}
    p=parameters(a,rule)
    if p is None:return fields
    for t,i in zip(*np.where(a['eligible'])):
        fields['shared'][t,i]=np.dot(np.r_[1.,a['query_c'][t],a['query_q'][t]],p['shared'])
        if a['active'][i]:
            fields['kge'][t,i]=np.dot(a['query_z'][t,i],p['kge'][i])
            fields['intercept'][t,i]=p['intercept'][i]
            fields['calendar'][t,i]=np.dot(a['query_c'][t]-p['nu'][i],p['calendar'][i])
            q=a['q0'] if rule=='K' else a['query_q'][t]
            fields['source'][t,i]=np.dot((q-p['mu'][i])/2,p['source'][i])
    index={'I':1,'S':2,'K':3}[rule]
    np.testing.assert_allclose(sum(fields.values())[a['eligible']],a['uncapped'][index][a['eligible']],atol=2.e-12,rtol=0)
    return fields


def self_test():
    for m in (9,17):
        H=helmert(m);np.testing.assert_allclose(np.einsum('ij,ik->jk',H,H,optimize=False),np.eye(m-1),atol=1.e-15)
        np.testing.assert_allclose(H.sum(0),0,atol=1.e-15)
        for source in ('I','S'):
            aa=3*m;kk=aa+m-1;dd=kk+3*(m-1);ss=dd+(2*(m-1) if source=='S' else 0)
            n=ss+6;text=np.array([format(Decimal(j%7)/Decimal(10),'E') for j in range(n)])
            payload={'parameter_source':np.array([source,source]),source+'_beta_decimal':text,
                source+'_beta_decimal_precision':np.array(40),'ids_'+source:np.arange(m),
                'helmert':H,'offsets_'+source:np.array([aa,kk,dd,ss]),'mu':np.zeros((17,2)),'nu':np.zeros((17,3))}
            p=parameters(payload,'S')
            assert p['source'].shape==(17,2)
            if source=='I':assert not p['source'].any()
    return dict(canonical_decimal=True,independent_helmert=True,matched_I_delta_zero=True)

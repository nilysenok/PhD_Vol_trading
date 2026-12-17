"""Original-unwhitened Decimal40 certificate fixtures, invented72D only."""
from decimal import Decimal
import numpy as np
from .architecture_solver import certify


def main():
    p=72;X=np.eye(p);P=np.eye(p)*22.;P[:51,:51]=np.eye(51)*(22/17)
    b=np.array([(-1.)**i*1e-6 for i in range(p)])
    q=np.arange(15)[:,None]+np.arange(15)[None,:]*.1
    P[56:71,56:71]+=np.einsum('ki,kj->ij',q,q,optimize=False)
    rho=(1+np.einsum('pq,q->p',P,b,optimize=False))*np.exp(b)
    strings=[format(Decimal('0.000001') if i%2==0 else Decimal('-0.000001'),'E') for i in range(p)]
    cert=certify(strings,40,X,rho,np.ones(p),P)
    assert cert['original_gradient_inf']<1e-11
    wrong=list(strings);wrong[0]=format(Decimal('0.001'),'E')
    try:certify(wrong,40,X,rho,np.ones(p),P)
    except ValueError as exc:assert str(exc)=='ORIGINAL_DENSE_GRADIENT_CERTIFICATE_FAIL'
    else:raise AssertionError('wrong original beta accepted')
    for precision,text in ((39,strings),(40,['NaN']+strings[1:])):
        try:certify(text,precision,X,rho,np.ones(p),P)
        except ValueError:pass
        else:raise AssertionError('invalid codec accepted')
    print('PASS841 canonicalDecimal40/mp55 ORIGINAL72D certificate; badoriginal/transformed-onlycannotpass; actual0')


if __name__=='__main__':main()

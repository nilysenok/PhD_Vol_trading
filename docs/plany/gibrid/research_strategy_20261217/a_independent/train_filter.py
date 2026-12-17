"""Independent canonical law and traced Joseph recursion; no production imports."""
import math
import numpy as np
from . import train_ad as a


def canonical(theta,location):
    n=len(location);d=4*n+1+n*(n+1)//2
    if theta.value.shape!=(d,):raise ValueError('independent canonical shape')
    phi=a.tanh(theta[2*n:3*n+1])
    if np.any(abs(phi.value)>=1):raise ArithmeticError('unrepresentable stable phi')
    private=a.exp(theta[3*n+1:4*n+1])
    if np.any(private.value<=0):raise ArithmeticError('unrepresentable positive q')
    q=a.concatenate([1-a.power(phi[:1],2),private])
    stationary=a.concatenate([a.Node([1.]),private/(1-a.power(phi[1:],2))])
    indices=np.tril_indices(n);packed=theta[4*n+1:];diagonal=np.flatnonzero(indices[0]==indices[1])
    positive=a.exp(packed[diagonal])
    if np.any(positive.value<=0):raise ArithmeticError('unrepresentable positive diagonal')
    values=packed+a.assemble(positive-packed[diagonal],packed.value.shape,diagonal)
    lower=a.assemble(values,(n,n),indices)
    noise=a.product(lower,lower.T)
    np.linalg.cholesky(noise.value)  # Domain validation only, never R inverse.
    h=a.assemble(theta[n:2*n],(n,n+1),(np.arange(n),np.zeros(n,dtype=int)))+np.c_[np.zeros(n),np.eye(n)]
    return theta[:n]+location,phi,q,stationary,h,noise


def geometric(phi,steps):
    # Finite sums, including negative phi and zero; no floors or hidden clipping.
    values=np.array([math.fsum(float(x)**(2*k) for k in range(steps)) for x in phi.value])
    derivative=np.array([math.fsum(2*k*float(x)**(2*k-1) for k in range(1,steps)) for x in phi.value])
    return a.Node(values,((phi,lambda g:g*derivative),))


def sym(matrix):return (matrix+matrix.T)*.5


def evaluate(coordinates,location,batches,tau):
    if not math.isfinite(tau) or tau<=0:raise ValueError('independent explicit tau')
    theta=a.Node(coordinates);alpha,phi,q,stationary,h,noise=canonical(theta,np.asarray(location))
    dim=len(phi.value);mean=a.Node(np.zeros(dim));covariance=a.diag(stationary)
    previous=batches[0][0];terms=[]
    for day,indices,logs in batches:
        delta=day-previous;previous=day
        if delta<0:raise ValueError('independent past order')
        if delta:
            factor=a.power(phi,delta);mean=factor*mean
            covariance=covariance*factor[:,None]*factor[None,:]+a.diag(q*geometric(phi,delta))
        if not len(indices):continue
        observation=h[indices];r=noise[np.ix_(indices,indices)]
        cross=a.product(covariance,observation.T)
        inverse,logdet=a.spd(sym(a.product(observation,cross)+r))
        residual=logs-alpha[indices]+r[np.diag_indices(len(indices))]*.5-a.product(observation,mean)
        term=(logdet+a.product(residual,a.product(inverse,residual))+len(indices)*math.log(2*math.pi))*.5
        terms.append(term+math.fsum(float(x) for x in logs))
        gain=a.product(cross,inverse);mean=mean+a.product(gain,residual)
        remainder=np.eye(dim)-a.product(gain,observation)
        covariance=sym(a.product(a.product(remainder,covariance),remainder.T)+a.product(a.product(gain,r),gain.T))
    nll=a.Node(math.fsum(float(term.value) for term in terms),tuple((term,lambda g:g) for term in terms))
    penalty=(theta*theta).sum()/(2*tau*tau);objective=nll+penalty
    objective.backward()
    return dict(J=float(objective.value),nll=float(nll.value),penalty=float(penalty.value),
                gradient=theta.grad.copy(),mean=mean.value.copy(),covariance=covariance.value.copy())

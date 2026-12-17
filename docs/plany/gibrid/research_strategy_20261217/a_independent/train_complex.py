"""Own sequential holomorphic objective for endpoint certificates, not fitting."""
import numpy as np
from .reference import mm
from .gradient_reference import logdet_pd


def objective(theta,c,batches,tau):
    t=np.asarray(theta);n=len(c);dtype=np.result_type(t.dtype,float)
    phi=np.tanh(t[2*n:3*n+1]);q=np.r_[1-phi[0]**2,np.exp(t[3*n+1:4*n+1])]
    h=np.c_[t[n:2*n],np.eye(n)];lower=np.zeros((n,n),dtype=dtype);pos=4*n+1
    for i in range(n):
        for j in range(i+1):
            lower[i,j]=np.exp(t[pos]) if i==j else t[pos];pos+=1
    r=mm(lower,lower.T);alpha=c+t[:n];stationary=q/(1-phi*phi)
    mean=np.zeros(n+1,dtype=dtype);p=np.diag(stationary);previous=batches[0][0];terms=[]
    for day,indices,logs in batches:
        delta=day-previous;previous=day
        if delta:
            f=phi**delta;geo=sum((phi**(2*k) for k in range(delta)),np.zeros_like(phi))
            mean=f*mean;p=p*f[:,None]*f[None,:]+np.diag(q*geo)
        if not len(indices):continue
        obs=h[indices];noise=r[np.ix_(indices,indices)];cross=mm(p,obs.T)
        s=mm(obs,cross)+noise;s=(s+s.T)/2
        e=logs-alpha[indices]+np.diag(noise)/2-mm(obs,mean)
        solved=np.linalg.solve(s,e);gain=np.linalg.solve(s,cross.T).T
        terms.append((len(indices)*np.log(2*np.pi)+logdet_pd(s)+np.sum(e*solved))/2+logs.sum())
        mean=mean+mm(gain,e);remainder=np.eye(n+1)-mm(gain,obs)
        p=mm(mm(remainder,p),remainder.T)+mm(mm(gain,noise),gain.T);p=(p+p.T)/2
    return sum(terms,np.array(0,dtype=dtype))+np.sum(t*t)/(2*tau*tau)


def certificate(theta,c,batches,tau):
    theta=np.asarray(theta);result=np.empty(len(theta))
    for i in range(len(theta)):
        probe=theta.astype(complex);probe[i]+=1j*1e-24
        result[i]=objective(probe,c,batches,tau).imag/1e-24
    return dict(J=float(objective(theta,c,batches,tau)),gradient=result)

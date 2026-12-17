"""Small synthetic full stacked MP65 oracle; never an historical optimizer."""
import mpmath as mp
import numpy as np


def objective(theta,c,logs,known,tau):
    t=list(map(lambda x:mp.mpf(float(x)),theta));n=len(c)
    phi=[mp.tanh(v) for v in t[2*n:3*n+1]]
    q=[1-phi[0]**2]+[mp.exp(v) for v in t[3*n+1:4*n+1]]
    stationary=[v/(1-p*p) for v,p in zip(q,phi)]
    lower=mp.zeros(n);pos=4*n+1
    for i in range(n):
        for j in range(i+1):
            lower[i,j]=mp.exp(t[pos]) if i==j else t[pos];pos+=1
    noise=lower*lower.T;h=mp.zeros(n,n+1)
    for i in range(n):h[i,0]=t[n+i];h[i,i+1]=1
    selected=np.argwhere(known);k=len(selected);s=mp.zeros(k);e=mp.zeros(k,1)
    for a,(day,i) in enumerate(selected):
        e[a]=mp.mpf(float(logs[day,i]))-mp.mpf(float(c[i]))-t[i]+noise[i,i]/2
        for b,(other,j) in enumerate(selected):
            s[a,b]=mp.fsum(h[i,l]*h[j,l]*stationary[l]*phi[l]**abs(int(day-other)) for l in range(n+1))
            if day==other:s[a,b]+=noise[i,j]
    nll=(k*mp.log(2*mp.pi)+mp.log(mp.det(s))+(e.T*mp.lu_solve(s,e))[0])/2 if k else mp.mpf(0)
    return nll+mp.fsum(mp.mpf(float(v)) for v in logs[known])+mp.fsum(v*v for v in t)/(2*mp.mpf(tau)**2)


def difference(a,b,c,logs,known,tau):
    with mp.workdps(65):return float(objective(b,c,logs,known,tau)-objective(a,c,logs,known,tau))

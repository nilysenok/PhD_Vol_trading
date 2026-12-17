"""Independent stable innovation differences around a numerical reference."""
import math
import numpy as np
from .reference import mm
from .train_predict import law,advance


def sym(x):return (x+x.T)/2


def dot(x,y):return math.fsum(float(a*b) for a,b in zip(x,y))


def solve(factor,x):return np.linalg.solve(factor.T,np.linalg.solve(factor,x))


def power_change(phi,change,n):
    if not n:return np.zeros_like(phi)
    return change*np.array([math.fsum(float(x+d)**k*float(x)**(n-1-k) for k in range(n))
                            for x,d in zip(phi,change)])


class Anchor:
    def __init__(self,theta,location,batches,tau):
        self.theta=np.array(theta);self.model=law(theta,location);self.tau=tau;self.rows=[]
        alpha,phi,q,stationary,h,r=self.model
        mean=np.zeros(len(phi));p=np.diag(stationary);previous=batches[0][0]
        for day,indices,logs in batches:
            delta=day-previous;previous=day;old_mean,old_p=mean,p
            mean,p=advance(self.model,mean,p,int(delta))
            row=dict(steps=delta,old_mean=old_mean,old_p=old_p,mean=mean,p=p,indices=indices)
            if len(indices):
                obs=h[indices];noise=r[np.ix_(indices,indices)];cross=mm(p,obs.T)
                s=sym(mm(obs,cross)+noise);chol=np.linalg.cholesky(s)
                residual=logs-alpha[indices]+np.diag(noise)/2-mm(obs,mean)
                z=solve(chol,residual);gain=solve(chol,cross.T).T
                row.update(h=obs,cross=cross,s=s,chol=chol,z=z,gain=gain)
                mean=mean+mm(gain,residual);t=np.eye(len(phi))-mm(gain,obs)
                p=sym(mm(mm(t,p),t.T)+mm(mm(gain,noise),gain.T))
            self.rows.append(row)

    def parameters(self,theta):
        delta=np.asarray(theta)-self.theta;n=len(self.model[0]);phi=self.model[1];q=self.model[2];c=self.model[3]
        tangent=np.tanh(delta[2*n:3*n+1]);dp=(1-phi*phi)*tangent/(1+phi*tangent)
        dq=np.r_[-2*phi[0]*dp[0]-dp[0]**2,q[1:]*np.expm1(delta[3*n+1:4*n+1])]
        denominator=1-phi[1:]**2;dd=-2*phi[1:]*dp[1:]-dp[1:]**2
        dc=np.r_[0.,(dq[1:]-c[1:]*dd)/(denominator+dd)]
        indices=np.tril_indices(n);lower=np.zeros((n,n));lower[indices]=self.theta[4*n+1:]
        lower[np.diag_indices(n)]=np.exp(np.diag(lower))
        dl=np.zeros_like(lower);dl[indices]=delta[4*n+1:]
        dl[np.diag_indices(n)]=np.diag(lower)*np.expm1(np.diag(dl))
        dr=mm(dl,lower.T)+mm(lower,dl.T)+mm(dl,dl.T)
        dh=np.zeros((n,n+1));dh[:,0]=delta[n:2*n]
        return delta,dp,dq,dc,dr,dh

    def difference(self,theta):
        delta,dp,dq,dc,dr,dh=self.parameters(theta)
        _,phi,q,_,_,_=self.model
        dm=np.zeros(len(phi));dP=np.diag(dc);terms=[]
        for row in self.rows:
            steps=row['steps']
            if steps:
                f=phi**steps;df=power_change(phi,dp,steps)
                geo=np.array([math.fsum(float(x)**(2*k) for k in range(steps)) for x in phi])
                dg=sum((power_change(phi,dp,2*k) for k in range(1,steps)),np.zeros_like(phi))
                dvariance=dq*geo+(q+dq)*dg
                combined=row['old_p']+dP
                dm=f*dm+df*(row['old_mean']+dm)
                dP=(dP*f[:,None]*f[None,:]+combined*df[:,None]*f[None,:]
                    +combined*f[:,None]*df[None,:]+combined*df[:,None]*df[None,:]+np.diag(dvariance))
            indices=row['indices']
            if not len(indices):continue
            h=row['h'];dh0=dh[indices];r=dr[np.ix_(indices,indices)]
            dC=mm(dP,h.T)+mm(row['p'],dh0.T)+mm(dP,dh0.T)
            dS=sym(mm(h,dC)+mm(dh0,row['cross'])+mm(dh0,dC)+r)
            de=-delta[indices]+np.diag(r)/2-mm(h,dm)-mm(dh0,row['mean'])-mm(dh0,dm)
            s1=row['s']+dS;factor=np.linalg.cholesky(sym(s1))
            whitened=np.linalg.solve(row['chol'],dS)
            whitened=np.linalg.solve(row['chol'],whitened.T).T
            eigenvalues=np.linalg.eigvalsh(sym(whitened))
            if np.any(eigenvalues<=-1):raise ArithmeticError('independent delta PD')
            z=row['z'];w=de-mm(dS,z)
            terms.append(.5*(math.fsum(np.log1p(eigenvalues))+2*dot(z,de)-dot(z,mm(dS,z))+dot(w,solve(factor,w))))
            innovation=dC-mm(row['gain'],dS)
            dm=dm+mm(dC,z)+mm(row['cross']+dC,solve(factor,w))
            dP=sym(dP-mm(dC,row['gain'].T)-mm(row['gain'],dC.T)
                    +mm(mm(row['gain'],dS),row['gain'].T)-mm(innovation,solve(factor,innovation.T)))
        prior=math.fsum(float(d)*(2*float(t)+float(d)) for t,d in zip(self.theta,delta))/(2*self.tau**2)
        result=math.fsum(terms)+prior
        if not math.isfinite(result):raise ArithmeticError('independent nonfinite delta')
        return result

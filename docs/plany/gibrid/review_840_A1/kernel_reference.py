"""Independent numerical formulas; callable on supplied arrays, no data readers."""
from collections import Counter
from datetime import date,timedelta
from math import fsum,isfinite
import numpy as np

CAP=11
NODES=tuple((e,a) for e in (0,1) for a in range(1,12))


def group(a):
    return 0 if a==1 else 1 if a==2 else 2 if a<=5 else 3 if a<=10 else 4


def state(values,valid):
    e=[-1]*len(values);age=[0]*len(values)
    for j in range(22,len(values)):
        if not all(valid[j-22:j+1]):continue
        e[j]=int(values[j]>fsum(values[j-22:j])/22)
        if e[j-1]>=0 and e[j]!=e[j-1]:age[j]=1
        elif e[j-1]==e[j] and age[j-1]:age[j]=min(11,age[j-1]+1)
        else:
            run=0
            for k in range(j,-1,-1):
                if e[k]!=e[j]:break
                run+=1
                if run==11:age[j]=11;break
    return np.array(e),np.array(age)


def measure(index,dates):
    count=Counter(index)
    if len(set(zip(index,dates)))!=len(index):raise ValueError('duplicate personal pair')
    active={i for i,n in count.items() if n>=22}
    if len(active)<9 or not set(index)<=active:raise ValueError('cold/unfiltered')
    D=len(set(dates));return np.array([D/(17*count[i]) for i in index]),D


def kernel(e,age,en,reward,weight):
    N=np.zeros((2,5,2));T=N.copy()
    for source in (0,1):
        for g in range(5):
            for target in (0,1):
                ids=[j for j in range(len(e)) if e[j]==source and group(age[j])==g and en[j]==target]
                N[source,g,target]=fsum(weight[j] for j in ids)
                T[source,g,target]=fsum(weight[j]*reward[j] for j in ids)
    pn=np.array([[fsum(N[e,:,z]) for z in (0,1)] for e in (0,1)])
    pt=np.array([[fsum(T[e,:,z]) for z in (0,1)] for e in (0,1)])
    pc=np.empty((2,2));mc=pc.copy();pa=np.empty((2,5,2));ma=pa.copy()
    P=np.zeros((3,22,22));R=P.copy()
    for e0 in (0,1):
        row=fsum(pn[e0])+22
        for z in (0,1):
            pc[e0,z]=(pn[e0,z]+11)/row
            mc[e0,z]=(pt[e0,z]+11)/(pn[e0,z]+11)
            for g in range(5):
                pa[e0,g,z]=(N[e0,g,z]+22*pc[e0,z])/(fsum(N[e0,g])+22)
                ma[e0,g,z]=(T[e0,g,z]+22*pc[e0,z]*mc[e0,z])/(N[e0,g,z]+22*pc[e0,z])
    for i,(e0,a) in enumerate(NODES):
        g=group(a)
        for z in (0,1):
            j=NODES.index((z,min(a+1,11) if z==e0 else 1))
            P[:,i,j]=pc[e0,z],pa[e0,g,z],pa[e0,g,z]
            R[0,i,j]=(pt[e0,z]+11)/(fsum(pn[e0])+22)
            R[1,i,j]=pa[e0,g,z]*mc[e0,z]
            R[2,i,j]=(T[e0,g,z]+22*pc[e0,z]*mc[e0,z])/(fsum(N[e0,g])+22)
    return dict(p=P,r=R,count=N,total=T,pc=pc,mc=mc,pa=pa,ma=ma,
        prior_probability=22/(N.sum(axis=2)+22),
        prior_reward=(22*pc[:,None,:])/(N+22*pc[:,None,:]),
        pooled_prior_reward=11/(pn+11))


def reward_vectors(model):
    """Backward rewards, computed once per fit; no current-query dependence."""
    result=np.empty((3,3,2,22))
    for rule in range(3):
        P,R=model['p'][rule],model['r'][rule]
        current=[fsum(row) for row in R]
        column=0
        for steps in range(23):
            following=[fsum(P[i,j]*current[j] for j in range(22)) for i in range(22)]
            if steps in (0,4,21):
                result[rule,column,0]=current;result[rule,column,1]=following;column+=1
            current=following
    return result


def quote(model,e,a,pi,ell,vectors=None):
    vectors=reward_vectors(model) if vectors is None else vectors
    node=NODES.index((int(e),int(a)))
    return ell*((1-pi)*vectors[:,:,0,node]+pi*vectors[:,:,1,node])


def presence(present,weekdays):
    out=np.empty((17,7));counts=[]
    for w in range(7):
        ids=[j for j,x in enumerate(weekdays) if x==w];counts.append(len(ids))
        if len(ids)<22:raise ValueError('PRESENCE_COLD')
        common=(fsum(sum(present[j])/17 for j in ids)+.5)/(len(ids)+1)
        for i in range(17):out[i,w]=(sum(int(present[j][i]) for j in ids)+22*common)/(len(ids)+22)
    return out,np.array(counts)

"""Independent target-free source prefix geometry; no primary math imports."""
from fractions import Fraction
import math
import numpy as np
from . import reserve_basis as B

def prefix(s,index,coordinates,calendar,take,counts):
    s=np.asarray(s);take=np.asarray(take,int);dates=np.unique(s[take]);d=len(dates)
    weights=[Fraction(d,17*int(counts[index[k]])) for k in take]
    source=[];c=[];a=[]
    for date in dates:
        at=np.flatnonzero(s[take]==date);positions=take[at]
        if len(set(index[positions]))!=len(positions):raise ValueError('duplicate origin/name')
        np.testing.assert_array_equal(coordinates[positions],np.broadcast_to(coordinates[positions[0]],(len(at),2)))
        np.testing.assert_array_equal(calendar[positions],np.broadcast_to(calendar[positions[0]],(len(at),4)))
        source.append(coordinates[positions[0]]);c.append(calendar[positions[0]])
        a.append(sum((weights[k] for k in at),Fraction()))
    source=np.asarray(source);c=np.asarray(c);total=sum(a,Fraction());prob=[float(w/total) for w in a]
    mean=lambda value:np.array([math.fsum(p*v for p,v in zip(prob,value[:,j])) for j in range(value.shape[1])])
    means=mean(source);cm=mean(c);x=source[:,0]-means[0]
    order=sorted(range(len(x)),key=lambda j:x[j]);inside=[]
    for numerator in (1,2):
        running=Fraction()
        for j in order:
            running+=a[j]
            if 3*running>=numerator*total:inside.append(x[j]);break
    knots=np.array([min(x),*inside,max(x)])
    out=dict(origins=dates,origin_weight_num=np.array([str(w.numerator) for w in a]),origin_weight_den=np.array([str(w.denominator) for w in a]),take=take,weights=np.array([float(w) for w in weights]),weight_num=np.array([str(w.numerator) for w in weights]),weight_den=np.array([str(w.denominator) for w in weights]),D=np.array(d),means=means,c_mean=cm,knots=knots,knots_valid=np.array((np.diff(knots)>0).all()))
    if not out['knots_valid']:return out
    out['basis_mean']=mean(B.basis(x,knots));f=np.column_stack((np.ones(len(c)),c-cm));gram=np.empty((5,5))
    for j in range(5):
        for k in range(j,5):gram[j,k]=gram[k,j]=math.fsum(p*row[j]*row[k] for p,row in zip(prob,f))
    terms=[]
    for left,right in zip(knots[:-1],knots[1:]):
        half=(right-left)/2;mid=(left+right)/2
        for row in B.basis([mid-half/math.sqrt(3),mid+half/math.sqrt(3)],knots,second=True):terms.append((half,row))
    jb=np.empty((3,3))
    for j in range(3):
        for k in range(j,3):jb[j,k]=jb[k,j]=math.fsum(w*row[j]*row[k] for w,row in terms)
    out.update(G=gram,JB=jb,M=np.eye(15)+np.kron(gram,jb));return out

def transform(g,coordinates,c):
    x=coordinates[:,0]-g['means'][0];u=coordinates[:,1]-g['means'][1];cc=c-g['c_mean']
    if not bool(g['knots_valid']):return cc,np.empty((len(x),0)),u
    pp=B.basis(x,g['knots'])-g['basis_mean']
    return cc,np.column_stack((pp,np.array([np.outer(ci,pi).reshape(-1) for ci,pi in zip(cc,pp)]).reshape(len(cc),12))),u

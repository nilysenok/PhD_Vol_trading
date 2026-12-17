"""Independent natural-cubic coordinates and exact-rational support; pure only."""
from decimal import Decimal
from fractions import Fraction
import numpy as np

def ratio_identity(vix,vix3m):
    if any(not isinstance(x,Decimal) or not x.is_finite() or x<=0 for x in (vix,vix3m)):
        raise ValueError('positive finite Decimal pair only')
    r=Fraction(vix3m)/Fraction(vix)
    return r.numerator,r.denominator

def basis(x,knots,second=False):
    x=np.asarray(x,float);k=np.asarray(knots,float)
    if len(k)!=4 or not np.isfinite(k).all() or not (np.diff(k)>0).all():
        raise ValueError('fixed two-interior-knot geometry')
    power,factor=(1,6.) if second else (3,1.)
    def d(j):return factor*(np.maximum(x-k[j],0.)**power-np.maximum(x-k[-1],0.)**power)/(k[-1]-k[j])
    return np.column_stack((np.zeros_like(x) if second else x,*[(d(j)-d(2))/(k[-1]-k[0])**2 for j in (0,1)]))

def roughness(knots):
    result=np.zeros((3,3))
    for left,right in zip(knots[:-1],knots[1:]):
        mid=(left+right)/2;half=(right-left)/2
        points=np.array([mid-half/np.sqrt(3),mid+half/np.sqrt(3)])
        for row in basis(points,knots,second=True):result+=half*np.outer(row,row)
    return result

def polynomial_roughness(knots):
    result=np.zeros((3,3))
    for left,right in zip(knots[:-1],knots[1:]):
        width=right-left;mid=(left+right)/2
        edge=basis(np.array([left,right]),knots,second=True)
        center=basis(np.array([mid]),knots,second=True)[0];slope=(edge[1]-edge[0])/width
        result+=width*np.outer(center,center)+(width**3/12)*np.outer(slope,slope)
    return result


def weighted_left_knots(values,weights):
    pairs=sorted((float(x),Fraction(w)) for x,w in zip(values,weights))
    if not pairs or any(not np.isfinite(x) or w<=0 for x,w in pairs):
        raise ValueError('finite levels and positive exact measure')
    total=sum(w for _,w in pairs);inside=[]
    for numerator in (1,2):
        cumulative=Fraction(0)
        for x,w in pairs:
            cumulative+=w
            if 3*cumulative>=numerator*total:inside.append(x);break
    knots=np.array([pairs[0][0],*inside,pairs[-1][0]])
    if not (np.diff(knots)>0).all():raise ValueError('tied primary knots')
    return knots

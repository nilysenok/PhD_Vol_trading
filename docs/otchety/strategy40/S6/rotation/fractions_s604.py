"""Independent S6-04 walk with rational state at each close."""
from fractions import Fraction as R
from math import isfinite


def solve(rows):
    out=dict(Q=False,LO=False,HA=False,HI=False,ZB=False,HB=False,BOX=False,HC=False,
             A=False,B=False,C=False,state="NOT_READY")
    grid=[None]*24
    previous=-1
    for i,op,h,l,c,v in rows:
        if type(i)!=int or not previous<i<=23:
            raise ValueError("out of order")
        if not all(map(isfinite,(op,h,l,c,v))) or not (l>0 and l<=op<=h and l<=c<=h and v>=0):
            raise ValueError("geometry")
        grid[i]=tuple(R(float(x)) for x in (l,h,c,v))
        previous=i
    unusable=[i for i,x in enumerate(grid) if x is None or x[3]==0]
    out.update(missing=grid.count(None),zero=len(unusable)-grid.count(None),
               first_bad=unusable[0] if unusable else -1,
               empty_mask=sum(2**j for j in unusable if grid[j] is not None))
    if unusable:
        return out
    weighted=usual=mass=0
    regions=[[],[],[]]
    for i,(l,h,c,v) in enumerate(grid):
        if i<12:
            price=(c+h+l)/3
            usual+=price/12
            weighted+=price*v
            mass+=v
            regions[0].extend((h,l))
        elif i>=18:
            regions[1+(i-18)//3].extend((h,l))
    f,f0,f1=map(min,regions)
    u,u0,u1=map(max,regions)
    out.update(F=float(f),U=float(u),f0=float(f0),u0=float(u0),f1=float(f1),u1=float(u1),
               C20=float(grid[20][2]),C23=float(grid[23][2]))
    if f==u:
        out["state"]="FLAT"
        return out
    depth=u-f
    a,b,w,z=f+depth/4,f+depth/2,weighted/mass,usual
    k=drop=hit=high_a=high_b=close_b=first_w=first_z=-1
    mask_w=mask_z=0
    earlier_a=earlier_b=False
    prev=grid[11][2]
    for i in range(12,24):
        l,h,c,v=grid[i]
        if k==-1 and c>=a and prev<a:
            k=i
        if k<0:
            earlier_a|=h>=b
        else:
            if c<a and drop<0:
                drop=i
            if c>=b and hit<0:
                hit=i
            if i>k and h>=b and high_a<0:
                high_a=i
        if i>=21:
            if c>=w:
                if first_w<0:
                    first_w=i
                if prev<w:
                    mask_w|=2**i
            if c>=z:
                if first_z<0:
                    first_z=i
                if prev<z:
                    mask_z|=2**i
        if first_w<0:
            earlier_b|=h>=u
        else:
            if c>=u and close_b<0:
                close_b=i
            if i>first_w and h>=u and high_b<0:
                high_b=i
        prev=c
    ratio=(prev-f)/depth
    jump=k!=-1 and grid[k][2]>=u
    out.update(state="READY",k=k,below=drop,middle=hit,first_w=first_w,first_z=first_z,
               a_high=high_a,a_close=hit,b_high=high_b,b_close=close_b,a_before=earlier_a and k>=0,
               b_before=earlier_b and first_w>=0,jump=jump,late=k==23,both_internal=min(w,z)>a and max(w,z)<u,
               quarter=int(4*ratio) if 0<=ratio<1 else -1,cross_w=mask_w,cross_z=mask_z,
               L=str(a),M=str(b),W=str(w),Z=str(z),distance=str(ratio))
    if k<0 or jump or not a<=prev<u:
        return out
    out["Q"]=True
    if prev<b:
        out["LO"]=True
        if k!=23 and min(grid[i][2] for i in range(k,24))>=a and hit==-1:
            out["HA"]=out["A"]=True
    if w>a and prev>=w:
        out["HI"]=True
        if grid[20][2]<w:
            out["HB"]=out["B"]=True
    out["ZB"]=max(a,grid[20][2])<z<=prev
    if min(f0,f1)>=f and max(u0,u1)<=u and 0<min(u0-f0,u1-f1) and max(u0-f0,u1-f1)<=depth/2:
        out["BOX"]=True
        if min(f1-f0,u1-u0)>0:
            out["HC"]=out["C"]=True
    return out


def margin(target,price):
    """Use the atanh series for log; each remaining term admits a geometric bound."""
    x,y=R(target),R(price)
    if min(x,y)<=0:
        raise ValueError("price")
    if x<=y:
        return -1
    z=(x-y)/(x+y)
    term=2*z
    partial=0
    odd=1
    cutoff=R(1,1000)
    while True:
        partial+=term/odd
        if partial>=cutoff:
            return 1
        odd+=2
        term*=z*z
        if partial+term/(odd*(1-z*z))<=cutoff:
            return -1

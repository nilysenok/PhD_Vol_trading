"""One common origin convention for morning, daytime and evening decisions."""
from dataclasses import replace
import numpy as np
from series07.late import strongest,fall
from .join import FILES as OLD,morning,calendar,choose,departure
from .corridor import regular
from .rules403 import prior

FILES=(*OLD,'streams.py','../series07/verify_late.py','../series07/verify_evening.py',
       '../series07/evening.py','../series07/rules315.py','../series05/rules230.py')


def build(p):
    m=morning(p)
    h=calendar(p)['T']
    t=choose(p,dict(T=departure))['T']
    late=strongest(p.close[:,:,45])&fall(p,49,51)
    w=regular(p)
    def rule(times,old=False):
        if old:
            low,mid,high=prior(p)
        else:
            ix=np.maximum(times[:,:,None]-np.arange(9,3,-1),0)
            x=np.take_along_axis(p.close,ix,axis=2)
            low,mid,high=x.min(2),np.median(x,axis=2),x.max(2)
        c=np.take_along_axis(p.close,(times-1)[:,:,None],axis=2)[:,:,0]
        return replace(m,reference=mid,shock=c-mid,scale=high-low)
    e=p.close[:,:,50]
    o=p.open[:,:,49]
    v=replace(m,reference=o,shock=e-o,scale=np.abs(e-o))
    return {1:(m,2),2:(rule(h,True),h),5:(rule(t),t),6:(v,51),7:(rule(w),w)},late

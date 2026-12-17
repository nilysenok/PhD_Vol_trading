"""Independent manufactured convex action reference; no source/model readers."""
import math
from scipy.optimize import brentq


def solve(b,lower,upper,barrier):
    if b==0:
        return 0.,0.
    r=lower if b>0 else upper
    def derivative(w):
        return b*(1-r*math.exp(-w*b))+barrier*w/(1-w)
    if derivative(0)>=0:
        return 0.,0.
    w=brentq(derivative,0.,math.nextafter(1.,0.),xtol=1e-14)
    value=max(ratio*math.expm1(-w*b)+w*b for ratio in (lower,upper))
    value+=barrier*(-math.log1p(-w)-w)
    return w,value


def run():
    from models_v2.gl3v.gibrid.per_task_hybrid.controller import action
    checked=0
    for b in (-2.,-.3,0.,.4,2.):
        for lower,upper in ((.3,.7),(.9,1.1),(1.2,2.1)):
            for barrier in (.01,.2,2.):
                w,value=solve(b,lower,upper,barrier)
                actual,objective=action(b,lower,upper,barrier)
                assert abs(actual-w)<1e-12 and abs(objective-value)<1e-12
                assert 0<=actual<1 and objective<=1e-12
                forecast=math.exp(actual*b)
                assert min(1.,math.exp(b))<=forecast<=max(1.,math.exp(b))
                checked+=1
    print('PASS independent convex worst-interval action/Brent root/geometric hull',checked)


if __name__=='__main__':run()

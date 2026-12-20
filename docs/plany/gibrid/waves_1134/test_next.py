"""Check the boundaries on an artificial calendar, including collinear directions."""
from time import perf_counter
import numpy as np
from . import next as fit, check_next
from .issue import compare_all, compare


def test():
    rng=np.random.default_rng(53541)
    def data(rows,scale,duplicate):
        def draw():
            return .001*np.exp(rng.normal(0,scale,size=(rows,17)))
        x={n:draw() for n in fit.NAMES}
        j=draw()
        d=j if duplicate else draw()
        y=(j*d)**.5*draw()/.001
        y[::3,1::3]=np.nan
        y[::9,::2]=0
        return x,j,d,draw(),y
    start=perf_counter()
    for scale,duplicate in [(.2,False),(.2,True),(.9,False)]:
        args=data(32,scale,duplicate)[:-1]
        past=[data(60,scale,duplicate) for _ in range(12)]
        for hist in [[],past[:1],past]:
            a,c=fit.combine(*args,hist)
            b,e=check_next.combine(*args,hist)
            assert a.shape==(50,32,17) and c.shape==(50,2)
            print(scale,duplicate,len(hist),compare_all(c,e,1e-9),compare(a,b,'PAIR'))
            assert not c[:20,1].any()
            if not hist:
                assert not c.any()
            for poison in [False,True]:
                inputs=fit.prefix(args,14,poison)
                for func in [fit.combine,check_next.combine]:
                    out,w=func(*inputs,hist)
                    compare(out[:,:14],a[:,:14],'PREFIX')
                    compare_all(c,w,1e-9)
    # Force each corner with disjoint directions and extremely different ratios.
    z=np.repeat([1.,0.],100)
    for r1,a in [(.001,0.),(100.,1.)]:
        for r2,b in [(.001,-1.),(100.,1.)]:
            np.testing.assert_array_equal(fit.minimize(z,1-z,z*r1+(1-z)*r2),[a,b])
    print('PASS 50 × 17',round(perf_counter()-start,2),'s')


if __name__=='__main__':
    test()

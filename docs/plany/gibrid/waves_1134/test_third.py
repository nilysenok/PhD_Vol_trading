"""Independent comparison on complete and incomplete synthetic samples."""
import numpy as np
from . import third, check_third
from .next import NAMES,prefix
from .issue import compare,compare_all


def test():
    rng=np.random.default_rng(1160)
    def sample(rows,mode):
        def draw(w=.4):
            return np.exp(w*rng.standard_normal((rows,17)))
        x={name:draw()*.0002 for name in NAMES}
        j=draw()*.0002
        u=j*draw(.2)
        if mode==1:
            u=j.copy()
        if mode==2:
            u=j*draw(.08)[:,0,None]
        y=draw()*.0002
        y[::3,::2]=0
        y[7::11,2::3]=np.nan
        return x,j,u,j*draw(.12),y
    for mode in range(3):
        data=sample(35,mode)[:-1]
        records=[sample(53,mode) for _ in range(12)]
        for hist in [[],records[:1],records]:
            a,c=third.combine(*data,hist)
            b,w=check_third.combine(*data,hist)
            print(mode,len(hist),compare_all(c,w,1e-9),compare(a,b,'SYNTH'))
            if not hist:
                x,j,u,v=data
                assert not c.any()
                base=np.stack([x[name] for name in NAMES])
                compare(a[:40],np.tile(base,(4,1,1)),'COLD0')
                compare(a[40:],base*j/u,'COLD1')
            if mode==1:
                assert not c[:30,1].any()
                compare(a[10:20],a[40:],'NULL')
            for poison in [False,True]:
                inputs=prefix(data,14,poison)
                for func in [third.combine,check_third.combine]:
                    out,coef=func(*inputs,hist)
                    compare(out[:,:14],a[:,:14],'PREFIX')
                    compare_all(coef,w,1e-9)
    print('PASS 50 × 17 including null, purely common and mixed steps')


if __name__=='__main__':
    test()

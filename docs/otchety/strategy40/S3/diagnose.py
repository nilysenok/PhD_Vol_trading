"""Half-period contrasts with predeclared matched entries, exits and alternative clocks."""
import sys
import numpy as np
from verify import BASE, a, HALVES


def comparisons(n,attempt):
    folder = BASE/str(n)/attempt
    dates = a.read_dates()
    masks = a.rubrics(dates)
    def read(name):
        with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
            return z['main_P'][-len(dates):],(z['main_G']-z['main_C'])[-len(dates):]
    for key in 'ABC':
        p,x = read(key)
        for ref in [key+'0',key+'1',key+'2','K0']:
            if not (folder/(ref+'.npz')).exists():
                continue
            q,y = read(ref)
            raw,equal = [],[]
            for label in HALVES:
                m = masks[label]
                c,d = p[m].sum(),q[m].sum()
                raw.append(a.PP*(x[m]-y[m]).sum())
                equal.append(a.PP*min(c,d)*(x[m].sum()/c-y[m].sum()/d) if min(c,d)>0 else np.nan)
            print(key,ref,'raw / matched',*(f'{v:+.3f}' for v in raw+equal))


if __name__=='__main__':
    comparisons(int(sys.argv[1]),sys.argv[2])

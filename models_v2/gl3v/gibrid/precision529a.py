"""K532A. Technical replay only, without scoring."""
from math import fsum
import sys
import subprocess
import numpy as np
import pandas as pd
from . import projection529 as p
from .g005_outputs import DATA
from .krug528_530 import source,HS,ENDS,KEY,boundary,ROOT


def refine(b,z,l,u):
    if (l==b).any() or (u==b).any():
        return b
    free = (l<b)&(b<u)
    knots = np.r_[l,u]
    a = max(knots[knots<b],default=0.)
    c = min(knots[knots>b],default=np.inf)
    r = np.clip((17+fsum(z[free]))/(17+free.sum()),a,c)
    if abs(r-b)>1e-12:
        raise ValueError('different optimum')
    return r


def replay(period,check,rows):
    data = p.prepare(ENDS[period])
    z = data[1]
    fits = {}
    folder = DATA/'krug_529a'
    folder.mkdir(exist_ok=True)
    for h in HS:
        name = f'H529_P63_{period}_h{h}.parquet'
        base = source(period,h)[KEY+['w','f_harj','L','C','M','D','H152_P22']]
        q = base[KEY].merge(data[0][KEY+p.FEATURES],on=KEY,how='left',validate='one_to_one')
        pd.testing.assert_frame_equal(q[KEY],base[KEY])
        current = pd.Series(np.nan,index=q.index)
        old = current.copy()
        for block,g in q.groupby(q.date.dt.to_period('Q')):
            cut = boundary(period,block)
            if cut not in fits:
                fits[cut] = p.fit(data,cut)
            stat,_,_,b = fits[cut][h]
            past = z[(z.h==h)&(z.tp<cut)&~z.drop_train]
            f,l,u = p.limits(past,stat)
            corrected = refine(b,(past.y/f).to_numpy(),l.to_numpy(),u.to_numpy())
            rows.append(dict(period=period,h=h,cut=str(cut.date()),original=b,refined=corrected))
            f,l,u = p.limits(g,stat)
            current.loc[g.index] = f*np.clip(corrected,l,u)
            old.loc[g.index] = f*np.clip(b,l,u)
        def output(v):
            u = base.w*base.f_harj+(1-base.w)*base.L
            new = (base.C*(base.M*(.75*u+.25*v)+base.D)).where(q.B.notna(),base.H152_P22)
            if not (np.isfinite(new)&new.gt(0)).all():
                raise ValueError('invalid')
            return base[KEY].assign(B=np.log(new/base.H152_P22),H529_P63=new)
        prev = pd.read_parquet(DATA/'krug_529'/name,columns=KEY+['B','H529_P63'])
        pd.testing.assert_frame_equal(output(old),prev,check_exact=True)
        dst = folder/name
        if not check:
            with dst.open('xb') as stream:
                output(current).to_parquet(stream,index=False,compression='zstd')
        pd.testing.assert_frame_equal(output(current),pd.read_parquet(dst),check_exact=True)
        print(period,h,len(q),flush=True)


if __name__=='__main__':
    card = ROOT/'kartochki/K532A_precision529.md'
    if card.read_bytes()!=subprocess.check_output(['git','show','04f118bab:'+str(card.relative_to(ROOT.parents[2]))]):
        raise ValueError('card')
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_precision529a.py',
                    'tests/gl3v_gibrid/test_projection529.py'],check=True)
    trace = []
    for period in ENDS:
        replay(period,'--check' in sys.argv,trace)
    path = ROOT/'g006/precision529a'
    path.mkdir(exist_ok=True)
    p.day.save(path/'coefficients.csv',pd.DataFrame(trace).to_csv(index=False),
               '--write-trace' not in sys.argv)

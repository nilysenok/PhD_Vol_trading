"""A full 21-column synthetic control and 10-field composition, with future labels changed."""
from dataclasses import replace
import numpy as np
from series10.fictitious import make
from series10.support import estimate,deep


def test_joint_support_and_last_label():
    rng=np.random.default_rng(424)
    rows=list(make('external'))[::4]
    panels={}
    for d in (0,1):
        panels[d]=[]
        for j,p in enumerate(rows):
            live=(j+d)%5!=1
            v=rng.normal(size=20)
            x=(*v[:7],1.,*v[8:],float(live))
            vals=rng.normal(size=4)
            mean=vals.mean()
            z=(*(vals-mean),*np.sign(vals),float(min(vals)<0<max(vals)),float(max(vals)<0))
            panels[d].append(replace(p,x=x,z=z if live else (0.,)*10))
    a,b,c,_=estimate(panels)
    assert (len(rows),len(b['t']),sum(map(deep,c)))==(408,221,12)
    assert a['late']['deep_pre']['X']['n']==a['t']['deep_pre']['X']['n']==51
    for d in panels:
        panels[d][-1]=replace(panels[d][-1],gross=9.e9)
    assert b==estimate(panels)[1]

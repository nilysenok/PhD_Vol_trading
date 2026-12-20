"""Age of the upper boundary, before the first shock."""
from .rules224 import GROUPS,PAIRS,MATCH,build,past_window,detail,FILES as PRIOR

FILES=(*PRIOR,'rules224.py')


def prior(w):
    old=w[:,:,:43].max(2)
    recent=w[:,:,43:-1].max(2)
    last=w[:,:,-1]
    near=last>=.95*w.max(2)
    return (near&(last>old)&(recent<old),
            near&(last<old)&(recent<=old)&(last>w[:,:,-2]),
            near&(w[:,:,-3:].min(2)>old),near)


def rules(p):
    return build(p,prior(past_window(p.close[:,:,45],63)))


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0)

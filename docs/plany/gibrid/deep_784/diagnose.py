from models_v2.gl3v.gibrid import screen784 as main
from collections import defaultdict
import numpy as np

def inspect_parameters(names,state,z,xp,t,h):
    assert h==1
    _,(data,y,a,b),active=state
    print('parameter stage n',len(y),'active',active,flush=True)
    if active:
        m=(22+y.astype(object).sum(0).astype(float)/main.r.prior.U)/(22+len(y))
        for j,k in enumerate(main.r.KEYS):
            print('input',k,flush=True)
            main.r.coefficients(data[...,j]/main.r.prior.U,y/main.r.prior.U,m,a,b,t,h)
    print('parameter stage passed',flush=True)

main.guard(783,True,784)
main.r.apply=inspect_parameters
main.score=lambda *args:None
main.blocks0=main.blocks
original=main.prev.receipts
def restricted(dates,names,rv,xp,h):
    if h!=1:
        raise SystemExit(0)
    return original(dates,names,rv,xp,h)
main.prev.receipts=restricted
main.branch('full',2016,defaultdict(list),None,True)

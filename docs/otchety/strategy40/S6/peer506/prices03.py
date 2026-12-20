"""Logarithmic price intervals. O is the first own opening, possibly before 10:00."""
import math
from published506 import require
from check506 import NOMINAL
from fractions import Fraction as Q

IDENTITIES={"to_six":("pre_open","first","hour"),
            "to_twelve":("to_six","wait_break","confirm"),
            "before":("gap","to_twelve","queue")}


def movement(x,near,group):
    idx,suffix={"path":("_n","_sum"),"shapes":("_mass","")}[group]
    links=IDENTITIES if group=="shapes" else {"before":("gap","pre_open","first","hour","wait_break","confirm","queue")}
    for name,terms in links.items():
        fields=(name,*terms)
        for k in fields:
            require(0<=x[k+idx] and (x[k+suffix] is None)==(x[k+idx]==0),"field coverage "+k)
        if x[name+idx]>0 and all(x[k+idx]==x[name+idx] for k in terms):
            near(x[name+suffix],math.fsum(x[k+suffix] for k in terms))


def shape(x,n,mass,net,near):
    require(x["n"]==n and x["mass"]==mass,"sample size")
    if not mass:
        require(x["net"] is None and all(v==0 for k,v in x.items() if k.endswith("_mass")),"empty shape")
        return
    if x["weighted"]:
        require(net is not None,"weighted target")
        near(Q(x["net"])/NOMINAL,net)
    movement(x,near,"shapes")
    if x["signed_gap"] is not None:
        require(x["abs_gap"]>=abs(x["signed_gap"])-2e-12,"gap magnitude")

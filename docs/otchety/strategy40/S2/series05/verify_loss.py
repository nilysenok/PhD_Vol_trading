"""Independent first-drop calendars for morning purchases."""
import numpy as np
import pandas as pd
from series03.verify import impulses,block
from .verify import reserve,confirm


def previous(p):
    e=pd.DataFrame(p.close[:,:,45]).shift()
    band=e.rolling(50)
    return (e>band.mean()+band.std()).values&(band.std().values>0)


def rebuild(p,sig,events,strong):
    x,s,_=next(impulses(p))
    hit=p.close[:,:,0]>p.close[:,:,1]
    for k,raw in zip('ABCD',events):
        chosen=reserve(p,block(p,raw)&strong,5)
        confirm(p,sig,k,x,s,np.roll(chosen,1,0)&hit)
    return dict.fromkeys('ABCD',2)


def verify230(p,sig):
    _,_,shock=next(impulses(p))
    y=pd.DataFrame(p.close[:,:,45])
    good=(y<y.shift()).values&(y.shift().rolling(6).count().values==6)
    up=good&(y.shift()>y.shift(6)).values
    a=up&(y*y<y.shift(6)*y.shift()).values
    b=up&(y<y.shift().rolling(5).min()).values
    c=good&(y.diff().shift().rolling(3).min()>0).values&(y<y.shift(4)).values
    return rebuild(p,sig,(a,b,c,good&shock),previous(p))

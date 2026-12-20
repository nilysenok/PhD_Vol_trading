"""One noon hour, three origins of pressure."""
from dataclasses import replace
import numpy as np
from book import Rule,shock
from rules62 import GROUPS, PAIRS,trade


def rules(p):
    morning=p.close[:,:,1:7]
    c=p.close[:,:,18]
    early=np.where(np.isfinite(morning).all(2),morning[:,:,5],np.nan)
    start=p.open[:,:,1]
    center=np.median(morning,axis=2)
    recent=p.open[:,:,17]
    relative=recent*(p.market[:,18,3]/p.market[:,17,0])[:,None]
    complete=p.present[:,:,17] & np.isfinite(p.market[:,17:19,0]).all(1)[:,None]
    inputs=[(start,early,c<np.sqrt(start*early)),(center,c,p.close[:,:,12]>=center),
            (np.where(complete,relative,np.nan),c,c<recent)]
    out={}
    for (a,b,_),(ref,last,allowed) in zip(PAIRS,inputs):
        x,s,e=shock(ref,last)
        rule=Rule(ref,x,s,e,e&allowed,np.full_like(x,np.inf),last,19,25)
        out[a]=rule
        out[b]=replace(rule,side=0)
    return out

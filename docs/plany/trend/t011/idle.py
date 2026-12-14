"""Available rights without previous channel. No hypothetical executions."""
from control import Fixed,np,T
f=Fixed()
for h in [f.row&(f.ds.year<2019),f.ds.year>=2019]:
    prior=np.roll(f.on,1,axis=0)
    for m in (prior,~prior):
        slots=h[:,None]&f.seat&m
        prev=f.close[np.arange(len(f.ds))-1]
        z=np.log(f.close/prev)
        print(int(slots.sum()), round(z[slots].sum()*100/3,3), int((f.on&slots).sum()))

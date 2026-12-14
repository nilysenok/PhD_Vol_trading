"""Own direct selected-bar predicates with exact binary64-volume arithmetic."""
from fractions import Fraction


def selected(rows,lo,hi,body=None):
    candidates=[r for r in rows if lo<=r.vremya.hour*60+r.vremya.minute<=hi and r.volume>0
        and (body is None or (r.close>r.open if body else r.close<r.open))]
    return sorted(candidates,key=lambda r:(-float(r.volume),r.vremya))


def above(rows,offset,last):
    k=3+offset;chosen=selected(rows,650,950)[:k]
    high=max((float(r.high) for r in chosen),default=None)
    stats=dict(bars=[int(r.bar) for r in chosen],H='' if high is None else high.hex())
    if len(chosen)<k:return stats,False,'support'
    ending=[r for r in rows if r.vremya.hour*60+r.vremya.minute in (1040,1050,1060)]
    return stats,bool(all(r.close>high for r in ending)),''


def after_negative(rows,offset,last):
    chosen=selected(rows,650,950,False)
    if not chosen:return dict(bar=-1,U='0',D='0',T='0'),False,'support'
    anchor=chosen[0];up=down=total=Fraction()
    for r in rows:
        if r.vremya<=anchor.vremya or r.volume<=0:continue
        weight=Fraction.from_float(float(r.volume));total+=weight
        if r.low>anchor.high:up+=weight
        if r.high<anchor.low:down+=weight
    q=Fraction(4+offset,12)
    return dict(bar=int(anchor.bar),U=str(up),D=str(down),T=str(total)),bool(total>0 and up-down>q*total),''


def rising(rows,offset,last):
    picks=[selected(rows,a,b,True) for a,b in ((650,770),(780,900),(910,1050))]
    points=[p[0] if p else None for p in picks]
    volumes=[Fraction.from_float(float(p.volume)) if p is not None else Fraction() for p in points]
    stats=dict(bars=[int(p.bar) if p is not None else -1 for p in points],volumes=list(map(str,volumes)))
    if any(p is None for p in points):return stats,False,'support'
    a,b,c=points
    price=a.low<b.low<c.low and last.close>c.high
    volume=2*volumes[2]>=Fraction(4+offset,4)*(volumes[0]+volumes[1])
    return stats,bool(price and volume),''

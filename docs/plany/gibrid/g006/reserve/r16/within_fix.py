"""R16-B only: full personal-loss contribution of each security."""
from collections import defaultdict
from fractions import Fraction
from numeric import fraction as Q
from expression import evaluate


def name_within(rows, base, field):
    groups=defaultdict(list)
    for r in rows:
        w=Fraction(int(r['num']),int(r['den']))
        groups[r['tp']].append((r['ticker'],w,Q(r['y']),Q(r[base]),Q(r[field])))
    rational=defaultdict(Fraction)
    logs=defaultdict(list)
    for items in groups.values():
        mass=sum(w for name,w,y,b,f in items)
        avgw=sum(w*y/b for name,w,y,b,f in items)/mass
        avgr=sum(w*y/f for name,w,y,b,f in items)/mass
        for name,w,y,b,f in items:
            zw=y/b/avgw
            zr=y/f/avgr
            rational[name]+=w*(zw-zr)
            logs[name].append((w,zr/zw))
    return {name:evaluate(rational[name],logs[name]) for name in rational}

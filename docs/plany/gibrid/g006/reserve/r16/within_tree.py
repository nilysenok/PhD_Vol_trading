"""R16-B_FAST: independent exact tree accumulation of full name contributions."""
from collections import defaultdict
from fractions import Fraction
from numeric import fraction as Q
from expression import evaluate
from rational_sum import tree_sum


def name_within_tree(rows,base,field):
    sessions=defaultdict(list)
    for r in rows:
        sessions[r['tp']].append((r['ticker'],Fraction(int(r['num']),int(r['den'])),
                                  Q(r['y'])/Q(r[base]),Q(r['y'])/Q(r[field])))
    linear,logarithmic=defaultdict(list),defaultdict(list)
    for participants in sessions.values():
        mass=tree_sum(w for _,w,_,_ in participants)
        center_w=tree_sum(w*z for _,w,z,_ in participants)/mass
        center_r=tree_sum(w*z for _,w,_,z in participants)/mass
        for name,w,zw,zr in participants:
            u,v=zw/center_w,zr/center_r
            linear[name].append(w*(u-v))
            logarithmic[name].append((w,v/u))
    result={}
    for name in linear:
        q=tree_sum(linear[name])
        result[name]=evaluate(q,logarithmic[name])
    return result

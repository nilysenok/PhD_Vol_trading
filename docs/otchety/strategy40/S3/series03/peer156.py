import math
from switch3 import check


def step(p,mem):
    run = mem.setdefault('run',[])
    emit = []
    if not p.price:
        run.clear()
        return emit
    if run and run[-1].price[0]!=p.price[0]:
        leader = run[0].price[0]
        if run[-1].lead==leader and len({leader,p.price[0],p.pace[0]})==3:
            emit.append('B')
        group = run[0].price[:4]
        if len(group)==4 and all(set(group)<=row.fresh for row in run+[p]):
            def price(row):
                return round(sum(math.log(row.close[leader]/row.close[t]) for t in group[1:])/3,12)
            if all(price(p)<price(row) for row in run):
                emit.append('A')
            if all(p.close[leader]<row.close[leader] and
                   p.close[group[1]]>row.close[group[1]] for row in run):
                emit.append('C')
        run.clear()
    run.append(p)
    return emit


def schedule(d):
    return check(d,step)

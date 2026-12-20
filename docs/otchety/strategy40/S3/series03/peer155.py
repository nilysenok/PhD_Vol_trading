from switch3 import check


def step(p,mem):
    high = [j for j in p.price if p.x[j]==p.x[p.price[0]]]
    last = mem.get('top',[])
    result = []
    if len(high)==1:
        if high==last:
            if not mem['found'] and p.lead is not None:
                result.append('A')
            peers = p.price[1:4]
            prev = mem['rivals']
            if len(peers)==len(prev)==3 and sum(j in prev for j in peers)<=1:
                result.append('C')
        elif len(last)>1 and high[0] in last and high[0]==mem['best']:
            result.append('B')
    mem.update(found=(high==last and mem.get('found',False)) or p.lead is not None,
               top=high,best=p.pace[0] if p.pace else None,rivals=p.price[1:4])
    return result


def schedule(d):
    return check(d,step)

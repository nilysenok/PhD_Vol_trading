from night3 import walk


LIVE = 'BE'


def review(d,p,key,s,old,held,fills,trace):
    i = p.day
    if not p.meeting:
        result = old.copy()
        for j,info in list(s['queue'].items()):
            if key in LIVE:
                start,loss = info
                step = walk(d,i,start,j)
                if step and round(sum(step[1])-loss,12)>=0:
                    result.add(j)
                    trace[j] = 3
                    del s['queue'][j]
            elif key=='C':
                incumbent,l,r = info
                one = walk(d,i,i-1,incumbent)
                two = walk(d,i,i-1,j)
                if one and two:
                    x,y = round(one[1][0],12),round(two[1][0],12)
                    if x>l or y>r:
                        del s['queue'][j]
                        if y>r and (x<=l or y>x):
                            result.discard(incumbent)
                            result.add(j)
                            trace[j] = 3
                        else:
                            trace[j] = 4
        return result if old!=result else None
    s['queue'] = {}
    names = p.base.copy()
    if p.init:
        return names
    if key in LIVE:
        for j in p.base-p.prev:
            if held[-1,j] or -1 not in fills[:,j]:
                continue
            path = walk(d,i,i-5,j)
            if not path:
                trace[j] = 5
                continue
            nights,days = path
            bad = next((t for t in range(4,-1,-1) if round(nights[t],12)<0),None)
            if bad is None:
                continue
            origin = 0 if key=='E' else bad
            ends = [5] if key=='E' else range(origin+1,6)
            if any(round(sum(days[origin:u])+nights[bad],12)>=0 for u in ends):
                trace[j] = 1
            else:
                trace[j] = 2
                names.discard(j)
                s['queue'][j] = i-5+origin,-nights[bad]
        return names
    pairs = list(zip(sorted(old-p.base),sorted(p.base-old)))
    if key in 'AD':
        pairs = pairs[:1]
    for a,j in pairs:
        begin = i-5 if key in 'AD' else i-2
        one,two = walk(d,i,begin,a),walk(d,i,begin,j)
        if not one or not two:
            trace[j] = 5
            continue
        x,y = [[round(v,12) for v in group[0]] for group in (one,two)]
        if key in 'AD':
            positive = [index for index,v in enumerate(x) if v>0]
            if not positive:
                continue
            valid = any(min(y[t-1:t+1])>0 for t in range(positive[-1]+2,5))
            if key=='D':
                valid = round(sum(two[0]),12)>0
        else:
            if not (min(x)<0<max(x) and min(y)<0<max(y) and (x[0]>0)!=(y[0]>0)):
                continue
            valid = key=='F' and round(sum(two[1]),12)>round(sum(one[1]),12)
            if key=='C':
                s['queue'][j] = a,round(max(one[1]),12),round(max(two[1]),12)
        trace[j] = 1 if valid else 2
        if not valid:
            names.remove(j)
            names.add(a)
    return names

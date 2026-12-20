import numpy as np


def signals(o,h,l,c,end):
    day_high,day_low = [],[]
    rows = {k:[] for k in 'ABC'}
    seen = []
    floor = None
    for i in np.flatnonzero(np.isfinite(c)):
        if end[i] and np.isfinite(c[i-8:i+1]).all():
            day_high.append(max(h[i-8:i+1]))
            day_low.append(min(l[i-8:i+1]))
            if len(day_high)>=10:
                up,down = (sorted(b[-5:])[2] for b in (day_high,day_low))
                above = all(sorted(b[-5:])[2]>sorted(b[-10:-5])[2] for b in (day_high,day_low))
                rows['A'].append((i,above and c[i]>up,c[i]<down))
        seen.append(i)
        if len(seen)>=5:
            center = seen[-3]
            low = l[center]
            pivot = all(l[j]>low for j in seen[-5:] if j!=center)
            rows['B'].append((i,pivot and floor is not None and low>floor and c[i]>h[center],
                              floor is not None and c[i]<floor))
            if pivot:
                floor = low
        if len(seen)>=36:
            before = sorted(c[seen[-36:-18]])
            now = sorted(c[seen[-18:]])
            rows['C'].append((i,now[4]>before[4] and now[-5]>before[-5] and c[i]>now[-5],
                              all(before[4]<=c[j]<=before[-5] for j in seen[-2:])))
    return {k:(np.array(a),np.array(b),np.array(d)) for k,v in rows.items() for a,b,d in [zip(*v)]}

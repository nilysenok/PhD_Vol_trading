import numpy as np


def signals(t,hour,o,h,l,c,k,right):
    allowed = {s:np.zeros(len(t),bool) for s in ['A','B','C','A2','B2','C2']}
    age = -1
    for i,live in enumerate(k):
        if not live:
            age = -1
            continue
        age += 1
        if age>=12:
            width = max(h[i-6:i])-min(l[i-6:i])
            prior = max(h[i-12:i-6])-min(l[i-12:i-6])
            if c[i]>max(h[i-6:i]):
                allowed['A2'][i] = True
                allowed['A'][i] = prior*.5-width>1e-10
        if age>=15:
            upper = max(h[i-5:i])
            lower = min(l[i-5:i])
            if c[i]>upper and lower>min(l[i-15:i-5]):
                allowed['B2'][i] = True
                allowed['B'][i] = abs(c[i-1]-o[i-5])<=(upper-lower)*.25+1e-10
        if not age:
            start = c[i]
            phase = rise = count = 0
            continue
        step = np.sign(c[i]-c[i-1])
        if not step:
            continue
        if phase!=step:
            if phase>0:
                rise = c[i-1]-start
                duration = count
            if phase<0 and rise>0:
                allowed['C2'][i] = True
                allowed['C'][i] = count>=duration and rise/2-(start-c[i-1])>1e-10
            count = 0
            start = c[i-1]
            phase = step
        count += 1
    return {key:(t,v,~k) for key,v in allowed.items()}

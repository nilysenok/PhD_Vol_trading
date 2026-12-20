"""Forward scan, one instrument. An active episode can set three support levels."""
import numpy as np


def signals(t,hours,o,h,l,c,k,right):
    out = {key:k.copy() for key in 'ABCH'}
    start = -1
    for i,live in enumerate(k):
        if live:
            if not i or not k[i-1]:
                start = base = i
                floor = None
                peaks = []
            if i>=start+2 and h[i-2]<h[i-1]>h[i]:
                peaks.append((h[i-1],min(l[base:i])))
                base = i
            if floor is None and t[i]%9==8 and i>=start+8 and t[i]-t[i-8]==8:
                low = min(l[i-8:i+1])
                if low>h[start]:
                    floor = low
            end = i
        elif start>=0 and i-end<=18 and right[i] and right[i-1]:
            stair = len(peaks)>=2 and peaks[-2][0]<peaks[-1][0] and c[i]>peaks[-2][1]
            for key,ok in zip('ABCH',(c[i]>c[start],floor is not None and c[i]>floor,stair,True)):
                out[key][i] = out[key][i-1] and ok
    return out

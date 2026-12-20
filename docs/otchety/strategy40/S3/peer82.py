import numpy as np
from math import log,sqrt


def signals(o,h,l,c,k,end):
    rows = np.zeros((3,len(k)),bool)
    for i in np.flatnonzero(k):
        if not i or not k[i-1]:
            u = max(h[i-50:i])
            start = i
            a = b = True
            phase = 'active'
            energy = log(c[i]/u)**2
        else:
            energy += log(c[i]/c[i-1])**2
            if i>=start+3 and max(c[i],c[i-1])<u:
                a = False
            if c[i]<u<=c[i-1] and energy and log(c[i]/u)/sqrt(energy)<=-.5:
                b = False
            if phase=='active' and c[i]<u:
                phase = 'collect'
                fail = i
            elif phase=='collect' and i==fail+5:
                phase = 'ready'
                floor,peak = min(l[i-4:i+1]),max(h[i-4:i+1])
            elif phase in ('ready','back'):
                if c[i]<floor:
                    phase = 'dead'
                elif c[i]>peak and c[i]>u:
                    phase = 'back'
        rows[:,i] = a,b,phase in ('active','back')
    return {key:(v,np.logical_not(v)) for key,v in zip('ABC',rows)}

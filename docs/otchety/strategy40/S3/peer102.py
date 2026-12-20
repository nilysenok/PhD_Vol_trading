import numpy as np


def signals(t,hour,o,h,l,c,k,right):
    allowed = np.tile(k,(3,1))
    restart = None
    blocked = -1
    carry = True
    needed = 0
    for i in range(1,len(c)):
        duration = hour[i]-hour[i-1]
        missing = t[i]-t[i-1]-1
        if duration>=96:
            restart = i
        if restart is not None:
            if k[i] and i>=restart+50 and c[i]>max(h[i-50:i]):
                restart = None
            else:
                allowed[0,i] = False
        if (duration>=72 or missing) and right[i-1] and right[i] and c[i]<=c[i-1]:
            blocked = t[i]//9
        if t[i]//9==blocked:
            allowed[1,i] = False
        if (0<missing<3 and duration<72) or (missing and needed):
            carry = allowed[2,i-1]
            needed = 17
        if needed:
            carry = carry and k[i]
            allowed[2,i] = carry
            needed -= 1
    out = {key:(t,v,~v) for key,v in zip('ABC',allowed)}
    for s in 'ABC':
        out[s+'2'] = t,k,~k
    return out

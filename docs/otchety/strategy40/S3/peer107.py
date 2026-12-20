import numpy as np


def signals(t,hour,o,h,l,c,k,right):
    n = len(t)
    a,b,d = np.zeros((3,n),bool)
    low = []
    carry = frozen = refused = False
    yes = no = 0
    for i,cell in enumerate(t):
        if i>=8 and cell%9==8 and t[i-8]==cell-8:
            low.append(min(l[i-8:i+1]))
            if len(low)>=3:
                if low[-1]<low[-2]<low[-3]:
                    frozen = True
                elif low[-1]>low[-2]>low[-3]:
                    frozen = False
        can = len(low)>=40 and min(low[-20:])>min(low[-40:-20])
        carry = right[i] and (k[i] or (carry and can))
        a[i],b[i] = carry,k[i] and not frozen
        if not k[i]:
            continue
        if i==0 or not k[i-1]:
            yes = no = 0
            refused = False
        elif i>=9:
            yes += int(c[i]>max(h[i-9:i]))
            no += int(c[i]<min(l[i-9:i]))
            refused |= no>yes
        d[i] = not refused
    return dict(A=a,B=b,C=d)

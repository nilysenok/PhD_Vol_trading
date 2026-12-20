import numpy as np


def chosen(pairs,close,opening,hh,changed):
    p = np.log(close)
    x = np.arange(22)[:,None]-10.5
    slopes = np.min([np.sum(p[k:k+22]*x,axis=0)/885.5 for k in (0,21,42)],axis=0)
    signs = np.sum(np.diff(p[-22::7],axis=0)>0,axis=0)
    slip = np.mean(abs(np.log(opening[-21:]/close[-22:-1])),axis=0)
    spare = max(0,(2-changed+2*len(pairs))//2)
    order = sorted(pairs,key=lambda q:(-hh[q[1]],q[1]))
    a = [q for q in pairs if round(float(21*(slopes[q[1]]-slopes[q[0]])),12)<.001]
    c = [(i,j) for i,j in pairs if signs[i]==signs[j]>0 and min(slip[i],slip[j])>0
         and round(float(slip[i]+slip[j]+.001),12)>0]
    return dict(A=a,B=order[spare:],C=c)

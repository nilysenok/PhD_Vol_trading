"""Separate own and peer histories; no step beyond the most recent priced session."""
import numpy as np
from math import fsum


def stats(d):
    records = [[[],[]] for _ in range(17)]
    category = np.full(17,-1)
    totals = np.zeros(17,int)
    keep = np.zeros(17,int)
    value = np.full(17,np.nan)
    for j in range(17):
        t = np.flatnonzero(d['fresh'][:,j])
        k,c,p = d['k'][t,j],d['c'][t,j],d['paid'][t,j]
        for i in np.flatnonzero(k[1:]&~k[:-1]&d['row'][t[1:]])+1:
            tag = int(c[i]>=c[i-1]*1.01)
            category[j] = tag
            if i+5<len(t):
                records[j][tag].append(np.log(c[i+5]/c[i])+fsum(p[i+1:i+6])-.001)
        eligible = k[:-1]&d['right'][t[:-1],j]&d['row'][t[:-1]]
        totals[j],keep[j] = eligible.sum(),(eligible&k[1:]).sum()
        if len(t)>=6 and t[-6]==len(d['k'])-6 and k[-1]:
            value[j] = np.log(c[-1]/c[-6])+fsum(p[-5:])-.001
    days = np.where(np.r_[True,np.diff(d['month'])!=0])[0]
    tenure = np.cumprod(d['right'][days][::-1],axis=0).sum(0)
    return category,records,totals,keep,value,tenure


def score(d):
    z = {k:np.full(17,np.nan) for k in 'ABCHGJFEL'}
    group,examples,n,s,w,m = stats(d)
    for j in np.flatnonzero(d['fresh'][-1]&d['k'][-1]):
        if group[j]>=0:
            own = examples[j][group[j]]
            other = [r for t in range(17) if t!=j for r in examples[t][group[j]]]
            if own:
                z['H'][j] = fsum(own)/len(own)
            if other:
                z['F'][j] = fsum(other)/len(other)
            z['A'][j] = z['H' if len(own)>=5 else 'F'][j]
        frequencies = [int(s[t])/int(n[t]) for t in range(17) if t!=j and n[t]]
        if n[j]:
            z['G'][j] = s[j]/n[j]
        if frequencies:
            p = fsum(frequencies)/len(frequencies)
            z['E'][j] = p
            z['B'][j] = (s[j]+20*p)/(n[j]+20)
        z['J'][j] = w[j]
        peers = np.where((m==m[j])&np.isfinite(w)&(np.arange(17)!=j))[0]
        if len(peers) and np.isfinite(w[j]):
            z['L'][j] = fsum(w[peers])/len(peers)
            z['C'][j] = w[j]-z['L'][j]
    return z

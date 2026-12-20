from night3 import bars,leaders
from roles3 import drive
import numpy as np


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','release','missing')}
    def step(p,s):
        i = p.day
        g,u,w = leaders(p,d)
        if p.init:
            s.update(start=i,prior=(g,u,w),waiting={})
            return dict.fromkeys('ABCDEF',p.target)
        out = {}
        for k,idx,j in [('B',0,g),('E',1,u)]:
            if j is not None and j==s['prior'][2] and j!=w and j!=s['prior'][idx]:
                out[k] = p.target
                if k=='B':
                    stats['B'][i,j] = 1
        s['prior'] = (g,u,w)
        if p.meeting:
            x,y = bars(d,i,s['start'])
            new = p.target&~p.previous['H']
            gain = (x+y).sum(0)
            for k,points in [('A',x),('D',y)]:
                keep = (gain-np.maximum(0,points.max(0))).round(12)>0
                out[k] = p.target&(~new|keep)
            stats['A'][i] = new&~out['A']&np.isfinite(gain)
            stats['missing'][i] = new&~np.isfinite(gain)
            for k,points in [('C',y),('F',x)]:
                value = points.sum(0)
                blocked = new&~(value.round(12)>=0)
                s['waiting'][k] = blocked,value
                out[k] = p.target&~blocked
                if k=='C':
                    stats['C'][i] = blocked&np.isfinite(value)
            s['start'] = i
        elif s['waiting']:
            x,y = bars(d,i,i-1)
            for k,points in [('C',y),('F',x)]:
                wait,value = s['waiting'][k]
                value += points[0]
                release = wait&(value.round(12)>=0)
                if release.any():
                    out[k] = p.previous[k]|release
                    wait[release] = False
                    if k=='C':
                        stats['release'][i] = release
        return out
    r,m = drive(d,'ABCDEF',step)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]

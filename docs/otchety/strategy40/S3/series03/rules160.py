from roles3 import drive
import numpy as np


def process(f,s):
    if f.init:
        s.update(start=f,j=None)
        return dict.fromkeys('ABCDEF',f.target)
    if f.meeting:
        j = f.lead
        new = f.target&~f.previous['H']
        add = f.first[new[f.first]][:1]
        lower = f.first[3:]
        subs = lower[f.passed[lower]][:1]
        base = s['start'].close[j] if s['start'].fresh[j] else np.inf
        idx = np.arange(len(new))
        s.update(j=j,w=f.target,new=new,first=np.isin(idx,add),other=np.isin(idx,subs),
                 start=f,base=base,own=idx==j,decision=None,prior=f.close[j],
                 peak=None,recovered=False,above=False)
    j = s['j']
    if j is None:
        return {}
    if f.fresh[j]:
        price = f.close[j]
        s['above'] |= price>s['base']
        if s['peak'] is None and price<s['prior']:
            s['peak'] = s['prior']
        if s['peak'] is not None and price>=s['peak']:
            s['recovered'] = True
        s['prior'] = price
    w = s['w']
    new = s['new']
    out = dict.fromkeys('ABCDEF',w)
    if not s['above']:
        out['A'],out['D'] = w&~s['first'],w&~new
    if new[j]:
        if f.meeting:
            out['B'],out['E'] = w&~s['own'],w&~new
        else:
            if s['decision'] is None:
                s['decision'] = f.lead==j
            if not s['decision']:
                out['B'] = out['E'] = (w&~s['own'])|s['other']
    if not s['recovered']:
        out['C'],out['F'] = w&(~new|s['own']),w&~new
    return {k:v for k,v in out.items() if f.meeting or np.any(v!=f.previous[k])}


def schedule(d):
    return drive(d,'ABCDEF',process)

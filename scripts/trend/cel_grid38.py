"""Round38: eleven new wpa(W,P) nodes, legacy252/50 control."""
from dataclasses import dataclass, fields, replace
import re
import cel_grid37 as G37
import cel_grid13 as G13
import cel_grid11 as G11

WINDOWS, LEVELS = (126, 252, 504), (45, 50, 55, 60)
FAMILY_RU38 = {'G8A': 'wpa126', 'G8B': 'wpa252', 'G8C': 'wpa504'}
S4W, S4X, S3H = G37.S4W, G37.S4X, G37.S3H
CONTROL = G37.make37('G7B', 'wp', 1, S4X).name
STEM = CONTROL.replace('wpa252', 'wpa{w}p{p}')[:-3]

@dataclass(frozen=True)
class P38(G37.P37):
    wp_win: int = 252
    wp_level_pct: int = 50

def make38(w, p):
    if type(w) is not int or type(p) is not int or w not in WINDOWS or p not in LEVELS:
        raise ValueError((w,p))
    if (w,p) == (252,50):
        return G37.all_by_name37()[CONTROL]
    q=G37.all_by_name37()[CONTROL]
    nm=STEM.format(w=w,p=p)
    return P38(**{**{f.name:getattr(q,f.name) for f in fields(G37.P37)},
                  'name':nm+'+dv', 'base':nm, 'src':nm,
                  'fam':list(FAMILY_RU38)[WINDOWS.index(w)],
                  'desc':q.desc.replace('252 сессий',f'{w} сессий').replace('не ниже 0,5',f'не ниже {p/100}'),
                  'wp_win':w,'wp_level_pct':p})

def parse_name(name):
    for suffix in ('+dv','+exd',''):
        if suffix and not name.endswith(suffix): continue
        stem=name[:-len(suffix)] if suffix else name
        if stem == CONTROL[:-3]: return 252,50,suffix
        m=re.fullmatch(re.escape(STEM).replace(r'\{w\}',r'(126|252|504)').replace(r'\{p\}',r'(45|50|55|60)'),stem)
        if m:
            w,p=map(int,m.groups())
            if (w,p)==(252,50): raise ValueError('legacy control must use canonical name')
            return w,p,suffix
    raise ValueError(name)

def krug38():
    pts=dv_points()
    return pts+[G13.to_base13(p) for p in pts]

def dv_points():
    return [make38(w,p) for w in WINDOWS for p in LEVELS if (w,p)!=(252,50)]

def family_nodes(fam):
    w=WINDOWS[list(FAMILY_RU38).index(fam)]
    return [make38(w,p).name for p in LEVELS]

def neighbours_names(name):
    w,p,suffix=parse_name(name)
    return [make38(w,q).name[:-3]+suffix for q in LEVELS if abs(q-p)==5]

def all_by_name38():
    out={**G37.all_by_name37(),**{p.name:p for p in krug38()}}
    out.update({G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()})
    return out

def base_of(name):
    return None if name==S4W else S4W

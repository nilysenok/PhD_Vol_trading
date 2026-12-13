"""Round39: three independent 2x2 episode-admission hypotheses."""
from dataclasses import dataclass, fields, replace
from functools import lru_cache
import cel_grid38 as G38
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU39={'G9A':'ADX episode admission','G9B':'EMA distance episode admission','G9D':'CLV episode admission'}
S4W,S4X,S3H=G38.S4W,G38.S4X,G38.S3H
SPECS={'G9A':('adx',(14,28),(20,25)),'G9B':('ema',(14,28),(15,25)),'G9D':('clv',(1,3),(50,75))}

@lru_cache(maxsize=1)
def _legacy():
    return G38.all_by_name38()

@dataclass(frozen=True)
class P39(G38.P38):
    wp_win:int=0
    wp_level_pct:int=0
    quality_kind:str=''
    quality_window:int=0
    quality_level:int=0

def make39(fam,w,q):
    if fam not in SPECS: raise ValueError(fam)
    kind,ws,qs=SPECS[fam]
    if type(w) is not int or type(q) is not int or w not in ws or q not in qs: raise ValueError((fam,w,q))
    base=_legacy()[S4X]
    token={'adx':f'adxe{w}q{q}','ema':f'em20a{w}z{q}e','clv':f'clve{w}q{q}'}[kind]
    stem=S4X[:-3].replace('+mf100e50',f'+{token}+mf100e50')
    args={f.name:getattr(base,f.name) for f in fields(G38.P38) if hasattr(base,f.name)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=S4X,
                desc=base.desc+f'; episode admission {token}, previous completed day only',
                quality_kind=kind,quality_window=w,quality_level=q,wp_win=0,wp_level_pct=0,cx=base.cx+1)
    return P39(**args)

def dv_points():
    return [make39(f,w,q) for f,(_,ws,qs) in SPECS.items() for w in ws for q in qs]

def krug39():
    p=dv_points()
    return p+[G13.to_base13(x) for x in p]

def all_by_name39():
    p=dv_points()
    return {**_legacy(),**{x.name:x for x in krug39()},
            **{G11.twin_name(x.name):replace(x,name=G11.twin_name(x.name),dv='dvs',r9='exd') for x in p}}

def parse_name(name):
    own={x.name:x for x in krug39()}
    own.update({G11.twin_name(x.name):x for x in dv_points()})
    if name not in own: raise ValueError(name)
    p=own[name]
    return p.quality_kind,p.quality_window,p.quality_level,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')

def neighbours_names(name):
    kind,w,q,suffix=parse_name(name)
    fam=next(f for f,x in SPECS.items() if x[0]==kind)
    return [p.name[:-3]+suffix for p in dv_points() if p.fam==fam and
            ((p.quality_window!=w)+(p.quality_level!=q)==1)]

def family_nodes(fam): return [p.name for p in dv_points() if p.fam==fam]
def base_of(name): return None if name==S4X else S4X

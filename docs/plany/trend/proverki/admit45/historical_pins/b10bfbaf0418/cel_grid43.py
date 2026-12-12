"""Preregistered common raw TR17, range overlap and latest close-high age."""
from dataclasses import dataclass,fields,replace
import cel_grid42 as G42
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU43={'G43A':'common raw-net-cash TR17 over calendar rate','G43B':'past adjacent-range overlap','G43C':'latest maximum close session age'}
SPECS={'G43A':('tr',(63,126),(0,2)),'G43B':('overlap',(10,20),(50,75)),'G43C':('age',(63,126),(5,10))}
S4X,S4W,S3H=G42.S4X,G42.S4W,G42.S3H
BASE=G42.all_by_name42()[S4X]  # One immutable descriptor, no historical catalog cache.

@dataclass(frozen=True)
class P43(G42.P42):
    q43_kind:str=''
    q43_x:int=0
    q43_y:int=0

def make43(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    prefix={'tr':'tre','overlap':'ove','age':'hage'}[kind]
    suffix='a' if kind=='age' else 'q'
    token=f'{prefix}{x}{suffix}{y}';stem=S4X[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G42.P42) if hasattr(BASE,f.name)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=S4X,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed43 '+token,q43_kind=kind,q43_x=x,q43_y=y,
                q42_kind='',q42_x=0,q42_y=0,q41_kind='',q41_x=0,q41_y=0,q40_kind='',q40_x=0,q40_y=0,quality_kind='',wp=0,wp_win=0,wp_level_pct=0)
    return P43(**args)

def dv_points():return [make43(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug43():
    p=dv_points();return p+[G13.to_base13(x) for x in p]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name43():
    old=G42.all_by_name42();own={p.name:p for p in krug43()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug43()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q43_kind,p.q43_x,p.q43_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q43_kind==kind and ((p.q43_x!=x)+(p.q43_y!=y)==1)]
def base_of(name):return None if name==S4X else S4X

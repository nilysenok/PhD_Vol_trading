"""Preregistered closed-week structure, base churn and close-only retest."""
from dataclasses import dataclass,fields,replace
import cel_grid41 as G41
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU42={'G42A':'closed weekly higher-range structure','G42B':'past original-phase churn','G42C':'close dip then frozen-level reclaim'}
SPECS={'G42A':('weekly',(2,4),(50,75)),'G42B':('churn',(20,60),(2,4)),'G42C':('retest',(5,10),(1,2))}
S4X,S4W,S3H=G41.S4X,G41.S4W,G41.S3H
BASE=G41.all_by_name41()[S4X]  # One immutable descriptor, no historical catalog cache.

@dataclass(frozen=True)
class P42(G41.P41):
    q42_kind:str=''
    q42_x:int=0
    q42_y:int=0

def make42(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    prefix={'weekly':'wste','churn':'pche','retest':'rte'}[kind]
    suffix='k' if kind=='churn' else 'p' if kind=='retest' else 'q'
    token=f'{prefix}{x}{suffix}{y}';stem=S4X[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G41.P41) if hasattr(BASE,f.name)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=S4X,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed42 '+token,q42_kind=kind,q42_x=x,q42_y=y,
                q41_kind='',q41_x=0,q41_y=0,q40_kind='',q40_x=0,q40_y=0,quality_kind='',wp=0,wp_win=0,wp_level_pct=0)
    return P42(**args)

def dv_points():return [make42(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug42():
    p=dv_points();return p+[G13.to_base13(x) for x in p]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name42():
    old=G41.all_by_name41();own={p.name:p for p in krug42()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug42()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q42_kind,p.q42_x,p.q42_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q42_kind==kind and ((p.q42_x!=x)+(p.q42_y!=y)==1)]
def base_of(name):return None if name==S4X else S4X

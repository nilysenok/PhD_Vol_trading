"""Preregistered independent RSI/acceleration/intraday phase filters."""
from dataclasses import dataclass,fields,replace
import cel_grid40 as G40
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU41={'G41A':'previous completed RSI','G41B':'nonoverlapping momentum acceleration','G41C':'completed intraday log C/O'}
SPECS={'G41A':('rsi',(14,28),(50,60)),'G41B':('accel',(21,42),(0,2)),'G41C':('ido',(21,63),(0,5))}
S4X,S4W,S3H=G40.S4X,G40.S4W,G40.S3H
BASE=G40.all_by_name40()[S4X]  # One immutable descriptor, no historical catalog cache.

@dataclass(frozen=True)
class P41(G40.P40):
    q41_kind:str=''
    q41_x:int=0
    q41_y:int=0

def make41(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    prefix={'rsi':'rsie','accel':'acce','ido':'idoe'}[kind]
    token=f'{prefix}{x}q{y}';stem=S4X[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G40.P40) if hasattr(BASE,f.name)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=S4X,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed41 '+token,q41_kind=kind,q41_x=x,q41_y=y,
                q40_kind='',q40_x=0,q40_y=0,quality_kind='',wp=0,wp_win=0,wp_level_pct=0)
    return P41(**args)

def dv_points():return [make41(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug41():
    p=dv_points();return p+[G13.to_base13(x) for x in p]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name41():
    old=G40.all_by_name40();own={p.name:p for p in krug41()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug41()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q41_kind,p.q41_x,p.q41_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q41_kind==kind and ((p.q41_x!=x)+(p.q41_y!=y)==1)]
def base_of(name):return None if name==S4X else S4X

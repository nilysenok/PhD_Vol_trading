"""Preregistered C02 revisit: independent rank, closed-phase giveback and loss tail."""
from dataclasses import dataclass,fields,replace
import cel_grid43 as G43
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU44={'G44A':'WPA with N4/5 and independent return-rank window','G44B':'closed H4 phase-profit giveback','G44C':'past own-session loss concentration'}
SPECS={'G44A':('rank',(4,5),(63,126)),'G44B':('giveback',(2,4),(50,75)),'G44C':('tail',(63,126),(50,75))}
S4X,S4W,S3H=G43.S4X,G43.S4W,G43.S3H
CONTROL='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
BASE=G43.all_by_name43()[CONTROL]

@dataclass(frozen=True)
class P44(G43.P43):
    q44_kind:str=''
    q44_x:int=0
    q44_y:int=0

def make44(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    token=f'rm{y}' if kind=='rank' else f'gbr{x}q{y}' if kind=='giveback' else f'ltce{x}q{y}'
    stem=CONTROL[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G43.P43) if hasattr(BASE,f.name)}
    if kind=='rank':
        stem=stem.replace('top3wS50',f'top{x}wS50')
        args['opts']=tuple((k,x if k=='top' else v) for k,v in BASE.opts)
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed44 '+token,q44_kind=kind,q44_x=x,q44_y=y,
                q43_kind='',q43_x=0,q43_y=0,q42_kind='',q42_x=0,q42_y=0,q41_kind='',q41_x=0,q41_y=0,
                q40_kind='',q40_x=0,q40_y=0,quality_kind='')
    return P44(**args)

def dv_points():return [make44(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug44():
    p=dv_points();return p+[G13.to_base13(x) for x in p]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name44():
    old=G43.all_by_name43();own={p.name:p for p in krug44()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog44 collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug44()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q44_kind,p.q44_x,p.q44_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q44_kind==kind and ((p.q44_x!=x)+(p.q44_y!=y)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

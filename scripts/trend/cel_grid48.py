# coding: utf-8
"""Published hybrid48: material downside mix, MA halfbook, finite RSI halfbook."""
from dataclasses import dataclass,fields,replace
import cel_grid47 as G47
import cel_grid13 as G13
import cel_grid11 as G11
FAMILY_RU48={'G48A':'material core/downside mix','G48B':'half core, half MA','G48C':'half core, half RSI long-only'}
SPECS={'G48A':('mix',(1,2),(0,1)),'G48B':('ma',(10,20),(3,5)),'G48C':('rsi',(2,3),(10,20))}
S4X,S4W,S3H=G47.S4X,G47.S4W,G47.S3H
CONTROL,BASE=G47.CONTROL,G47.BASE
SCIENCE_SHA='8272049543f3c986f8cf08708beb6675b060df637f50aa419e92ca3b025761bf'
HISTORY_CAP48=127
@dataclass(frozen=True)
class P48(G47.P47):
    q48_kind:str=''
    q48_x:int=0
    q48_y:int=0

def make48(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    token={'mix':f'mx60q50a{x}of3r{y}','ma':f'mc{x}r{y}b50','rsi':f'sr{x}q{y}t5b50'}[kind]
    stem=CONTROL[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G47.P47) if hasattr(BASE,f.name)}
    for round_ in range(40,48):args.update({f'q{round_}_kind':'',f'q{round_}_x':0,f'q{round_}_y':0})
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed hybrid48 '+token,q48_kind=kind,q48_x=x,q48_y=y,
                quality_kind='',wp_win=504,wp_level_pct=50)
    return P48(**args)
def dv_points():return [make48(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug48():
    points=dv_points();return points+[G13.to_base13(p) for p in points]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name48():
    old=G47.all_by_name47();own={p.name:p for p in krug48()}
    if set(old)&set(own) or len(own)!=24:raise ValueError('catalog48 collision before count')
    twins={G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}
    if (set(old)|set(own))&set(twins):raise ValueError('catalog48 twin collision')
    return {**old,**own,**twins}
def parse_name(name):
    own={p.name:p for p in krug48()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name];return p.q48_kind,p.q48_x,p.q48_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q48_kind==kind and ((p.q48_x!=x)+(p.q48_y!=y)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

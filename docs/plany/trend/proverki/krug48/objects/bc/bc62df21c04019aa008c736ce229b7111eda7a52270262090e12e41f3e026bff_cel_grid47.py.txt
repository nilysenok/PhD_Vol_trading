"""Published round47: calendar books, three voters, core/pullback books."""
from dataclasses import dataclass,fields,replace
import cel_grid46 as G46
import cel_grid13 as G13
import cel_grid11 as G11
FAMILY_RU47={'G47A':'two C02 calendars','G47B':'three voters','G47C':'half core, half pullback'}
SPECS={'G47A':('calendar',(6,11),(1,2)),'G47B':('votes',(10,20),(2,3)),'G47C':('pullback',(2,3),(1,3))}
S4X,S4W,S3H=G46.S4X,G46.S4W,G46.S3H
CONTROL,BASE=G46.CONTROL,G46.BASE
SCIENCE_SHA='239d6678a8f4b6dc0b587de113c1f33c761d6b9b9e71455e136b4ea5c055f6d2'
HISTORY_CAP47=127
@dataclass(frozen=True)
class P47(G46.P46):
    q47_kind:str=''
    q47_x:int=0
    q47_y:int=0

def make47(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    token={'calendar':f'stcal{x}e{y}','votes':f'v3dn{x}q{y}','pullback':f'pb{x}t{y}b50'}[kind]
    stem=CONTROL[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G46.P46) if hasattr(BASE,f.name)}
    for round_ in range(40,47):args.update({f'q{round_}_kind':'',f'q{round_}_x':0,f'q{round_}_y':0})
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed47 '+token,q47_kind=kind,q47_x=x,q47_y=y,
                quality_kind='',wp_win=504,wp_level_pct=50)
    return P47(**args)
def dv_points():return [make47(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug47():
    points=dv_points();return points+[G13.to_base13(p) for p in points]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name47():
    old=G46.all_by_name46();own={p.name:p for p in krug47()}
    if set(old)&set(own) or len(own)!=24:raise ValueError('catalog47 collision before count')
    twins={G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}
    if (set(old)|set(own))&set(twins):raise ValueError('catalog47 twin collision')
    return {**old,**own,**twins}
def parse_name(name):
    own={p.name:p for p in krug47()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name];return p.q47_kind,p.q47_x,p.q47_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q47_kind==kind and ((p.q47_x!=x)+(p.q47_y!=y)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

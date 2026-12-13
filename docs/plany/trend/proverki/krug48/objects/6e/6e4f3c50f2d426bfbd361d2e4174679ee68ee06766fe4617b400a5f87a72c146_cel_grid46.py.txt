"""Preregistered46: three realised past-shape features on fixed C02."""
from dataclasses import dataclass,fields,replace
import cel_grid45 as G45
import cel_grid13 as G13
import cel_grid11 as G11
FAMILY_RU46={'G46A':'lag1 autocorrelation','G46B':'downside squared share','G46C':'gap/body sign disagreement'}
SPECS={'G46A':('autocorr',(20,60),(0,15)),'G46B':('downside',(20,60),(35,50)),'G46C':('disagreement',(20,40),(25,50))}
S4X,S4W,S3H=G45.S4X,G45.S4W,G45.S3H
CONTROL,BASE=G45.CONTROL,G45.BASE
@dataclass(frozen=True)
class P46(G45.P45):
    q46_kind:str=''
    q46_x:int=0
    q46_y:int=0

def make46(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    token={'autocorr':'acfe','downside':'dse','disagreement':'dise'}[kind]+f'{x}q{y}'
    stem=CONTROL[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G45.P45) if hasattr(BASE,f.name)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed46 '+token,q46_kind=kind,q46_x=x,q46_y=y,
                q45_kind='',q45_x=0,q45_y=0,q44_kind='',q44_x=0,q44_y=0,
                q43_kind='',q43_x=0,q43_y=0,q42_kind='',q42_x=0,q42_y=0,
                q41_kind='',q41_x=0,q41_y=0,q40_kind='',q40_x=0,q40_y=0,quality_kind='',wp_win=504,wp_level_pct=50)
    return P46(**args)
def dv_points():return [make46(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug46():
    points=dv_points();return points+[G13.to_base13(p) for p in points]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name46():
    old=G45.all_by_name45();own={p.name:p for p in krug46()}
    if set(old)&set(own):raise ValueError('catalog46 collision before count')
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug46()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name];return p.q46_kind,p.q46_x,p.q46_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q46_kind==kind and ((p.q46_x!=x)+(p.q46_y!=y)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

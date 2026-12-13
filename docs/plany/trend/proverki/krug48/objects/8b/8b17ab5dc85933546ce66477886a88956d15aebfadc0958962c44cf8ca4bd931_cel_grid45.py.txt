"""Preregistered45: tail horizon, fixed504 breadth, joint tail/range overlap."""
from dataclasses import dataclass,fields,replace
import cel_grid44 as G44
import cel_grid13 as G13
import cel_grid11 as G11

FAMILY_RU45={'G45A':'tail42/84 horizon revisit','G45B':'tail63q75/WPA504 threshold and breadth','G45C':'joint tail63q75 and range overlap'}
SPECS={'G45A':('tail',(42,84),(50,75)),'G45B':('breadth',(50,60),(2,4)),'G45C':('overlap',(10,20),(50,75))}
S4X,S4W,S3H=G44.S4X,G44.S4W,G44.S3H
CONTROL=G44.CONTROL
BASE=G44.BASE

@dataclass(frozen=True)
class P45(G44.P44):
    q45_kind:str=''
    q45_x:int=0
    q45_y:int=0

def make45(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    token=f'ltce{x}q{y}' if kind=='tail' else 'ltce63q75'+(f'+ove{x}q{y}' if kind=='overlap' else '')
    stem=CONTROL[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args={f.name:getattr(BASE,f.name) for f in fields(G44.P44) if hasattr(BASE,f.name)}
    if kind=='breadth':
        stem=stem.replace('wpa504p50top3wS50',f'wpa504p{x}top{y}wS50')
        args['opts']=tuple((k,y if k=='top' else v) for k,v in BASE.opts)
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=BASE.cx+1+(kind=='overlap'),
                desc=BASE.desc+'; fixed45 '+token+(f'; main WPA504p{x}/N{y}, shadowN3p50' if kind=='breadth' else ''),
                q45_kind=kind,q45_x=x,q45_y=y,wp_win=504,wp_level_pct=x if kind=='breadth' else 50,
                q44_kind='',q44_x=0,q44_y=0,q43_kind='',q43_x=0,q43_y=0,q42_kind='',q42_x=0,q42_y=0,
                q41_kind='',q41_x=0,q41_y=0,q40_kind='',q40_x=0,q40_y=0,quality_kind='')
    return P45(**args)

def dv_points():return [make45(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug45():
    points=dv_points();return points+[G13.to_base13(p) for p in points]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name45():
    old=G44.all_by_name44();own={p.name:p for p in krug45()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog45 collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug45()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q45_kind,p.q45_x,p.q45_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q45_kind==kind and ((p.q45_x!=x)+(p.q45_y!=y)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

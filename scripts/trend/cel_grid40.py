"""Three fixed 2x2 ideas, explicit rank/abs coupling and unchanged base."""
from dataclasses import dataclass,fields,replace
import cel_grid39 as G39
import cel_grid13 as G13
import cel_grid11 as G11
import cel_grid2 as G2

FAMILY_RU40={'G40A':'broader composite-rank selection','G40B':'rising own SMA phase admission','G40C':'current observed H1-open gap phase admission'}
SPECS={'G40A':('rank',(5,8),(42,63)),'G40B':('sma',(63,126),(10,21)),'G40C':('gap',(14,28),(50,100))}
S4X,S4W,S3H=G39.S4X,G39.S4W,G39.S3H
# Only an immutable base descriptor, not a new whole-history catalog cache.
BASE=G39.all_by_name39()[S4X]

@dataclass(frozen=True)
class P40(G39.P39):
    q40_kind:str=''
    q40_x:int=0
    q40_y:int=0

def make40(fam,x,y):
    if fam not in SPECS:raise ValueError(fam)
    kind,xs,ys=SPECS[fam]
    if type(x) is not int or type(y) is not int or x not in xs or y not in ys:raise ValueError((fam,x,y))
    args={f.name:getattr(BASE,f.name) for f in fields(G39.P39) if hasattr(BASE,f.name)}
    extra={}
    if kind=='rank':
        token=f'ch126{("."+str(y)) if y!=63 else ""}a{y}top{x}wS50'
        stem=S4X[:-3].replace('ch126a63top3wS50',token)
        extra=dict(cr=y if y!=63 else 0,la=y,ch=126,rk=token.split('top')[0],opts=G2.opts(top=x,wts='N'),wm='S50')
    else:
        token=f'smre{x}k{y}' if kind=='sma' else f'gape{x}z{y}'
        stem=S4X[:-3].replace('+mf100e50','+'+token+'+mf100e50')
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=S4X,cx=BASE.cx+1,
                desc=BASE.desc+'; fixed40 '+token,q40_kind=kind,q40_x=x,q40_y=y,quality_kind='',wp_win=0,wp_level_pct=0,**extra)
    return P40(**args)

def dv_points():return [make40(f,x,y) for f,(_,xs,ys) in SPECS.items() for x in xs for y in ys]
def krug40():
    p=dv_points();return p+[G13.to_base13(x) for x in p]
def family_nodes(fam):return [p.name for p in dv_points() if p.fam==fam]
def all_by_name40():
    old=G39.all_by_name39();own={p.name:p for p in krug40()}
    collision=set(old)&set(own)
    if collision:raise ValueError('catalog collision before count: '+str(sorted(collision)))
    return {**old,**own,**{G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}}
def parse_name(name):
    own={p.name:p for p in krug40()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name]
    return p.q40_kind,p.q40_x,p.q40_y,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    kind,x,y,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if p.q40_kind==kind and ((p.q40_x!=x)+(p.q40_y!=y)==1)]
def base_of(name):return None if name==S4X else S4X

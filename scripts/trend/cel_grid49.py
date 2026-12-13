# coding: utf-8
"""Preregistered family8: fixed native A128 plus projected original S3h teacher."""
from dataclasses import dataclass,fields,replace
import cel_grid48 as G48
import cel_grid13 as G13
import cel_grid11 as G11
FAMILY_RU49={'G49A':'fixed A128 and projected original H1 teacher'}
SPECS={'G49A':('teacher',(1,2),(0,1))}
S4X,S4W,S3H=G48.S4X,G48.S4W,G48.S3H
CONTROL,BASE=G48.CONTROL,G48.BASE
SCIENCE_SHA='3480d9bac9be177c0e8156fbeb8eb7b4575728ef121d921bc21d6934799722c2'
HISTORY_CAP49=129
ANCHOR=G48.make48('G48A',2,1)
@dataclass(frozen=True)
class P49(G48.P48):
    q49_a:int=0
    q49_r:int=0

def make49(fam,a,r):
    if fam!='G49A' or type(a) is not int or type(r) is not int or a not in (1,2) or r not in (0,1):raise ValueError((fam,a,r))
    stem=ANCHOR.name[:-3].replace('+mx60',f'+t3a{a}of3r{r}+mx60')
    args={f.name:getattr(ANCHOR,f.name) for f in fields(G48.P48)}
    args.update(name=stem+'+dv',base=stem,src=stem,fam=fam,bs=CONTROL,cx=ANCHOR.cx+1,
                desc=ANCHOR.desc+'; material fixed H1 teacher hybrid49',q49_a=a,q49_r=r)
    return P49(**args)
def dv_points():return [make49('G49A',a,r) for a in (1,2) for r in (0,1)]
def krug49():
    points=dv_points();return points+[G13.to_base13(p) for p in points]
def family_nodes(fam):
    if fam not in FAMILY_RU49:raise ValueError(fam)
    return [p.name for p in dv_points()]
def all_by_name49():
    old=G48.all_by_name48();own={p.name:p for p in krug49()}
    if set(old)&set(own) or len(own)!=8:raise ValueError('catalog49 collision before count')
    twins={G11.twin_name(p.name):replace(p,name=G11.twin_name(p.name),dv='dvs',r9='exd') for p in dv_points()}
    if (set(old)|set(own))&set(twins):raise ValueError('catalog49 twin collision')
    return {**old,**own,**twins}
def parse_name(name):
    own={p.name:p for p in krug49()};own.update({G11.twin_name(p.name):p for p in dv_points()})
    if name not in own:raise ValueError(name)
    p=own[name];return 'teacher',p.q49_a,p.q49_r,('+exd' if name.endswith('+exd') else '+dv' if name.endswith('+dv') else '')
def neighbours_names(name):
    _,a,r,s=parse_name(name)
    return [p.name[:-3]+s for p in dv_points() if ((p.q49_a!=a)+(p.q49_r!=r)==1)]
def base_of(name):return None if name==CONTROL else CONTROL

"""One possible reinvestment, and only after the parent position was sold."""
import numpy as np
from book import charge,price
from .rules267 import choose,shocks,detail as ordinary
from .rules292 import sources,build,contrast,tag,coverage,MATCH,VARIABLE,FILES as OLD
FILES=(*OLD,'rules292.py')
GROUPS=[tuple('ABCDTUVW')]
PAIRS=[('A','D',0.),('B','T',0.),('C','U',0.)]


def repeat(p,src):
    z,s,u=shocks(p)
    raw=choose(p,'R',z,s,u)
    at=u.argmax(2)*3+7
    from dataclasses import replace
    y=np.take_along_axis(p.open,at[:,:,None],2)[:,:,0]
    val=lambda a:np.take_along_axis(a,u.argmax(2)[:,:,None],2)[:,:,0]
    src[3]=replace(raw,reference=y,shock=val(z),scale=val(s)),at+3
    g,f=p.close[:,:,0],p.close[:,:,1]
    src[4]=replace(raw,reference=g,shock=np.log(f/g),scale=np.ones_like(g)),2
    return u.any(2),f<g


def assign(p,initial,flag,mode,late,down):
    code=flag*initial
    due=np.full(code.shape,224)
    parent=np.full(code.shape,-1)
    for i,j in zip(*np.where(initial)):
        parent[i,j]=i-p.first
        if mode in 'VW':
            continue
        due[i,j]=62
        if mode in 'DT':
            continue
        for t in (i+2,i+3):
            if (late if mode=='A' else down)[t,j]:
                if mode!='C' or late[t,j]:
                    assert not code[t,j]
                    code[t,j]=3 if mode in 'AC' else 4
                    due[t,j]=54*(i+4-t)+8
                    parent[t,j]=i-p.first
                break
    return code,due,parent


def prepare(p,k,row,cfg,earlier):
    tag(p,k,row,cfg,earlier)
    d,j=row['day'],row['j']
    first=row['episode']=p.episode[k][p.first+d,j]
    if first==d:
        row['effective']=1
    else:
        original,=earlier[(earlier['day']==first)&(earlier['j']==j)]
        row['effective']=int(original['q']>0 and original['day']+original['sell']//54<d)


def rules(p):
    src=sources(p)
    late,down=repeat(p,src)
    code,due,p.episode={},{},{}
    for k in GROUPS[0]:
        n=2 if k in 'BTW' else 1
        code[k],due[k],p.episode[k]=assign(p,src[n][0].signal,n,k,late,down)
    result=build(p,src,code,due)
    p.extra_fields.extend([('episode','i4'),('effective','i1')])
    p.adjust,p.prepare=True,prepare
    return result


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        ref=dict(A='D',B='T',C='U').get(k,'D')
        prox={k:x,'D':b[ref]}
        rows={k:arr[k],'D':arr[ref]}
        extra[k]=ordinary(p,prox,rows,cfg)[k]
        again=x['origin']>=3
        used=x['q']>0
        extra[k].update(counts=[(used&(x['origin']==h)).sum() for h in range(1,5)],
                        pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)],
                        no_parent=(again&(x['effective']==0)).sum(),planned=again.sum(),
                        repeats=[(used&again&m).sum() for m in (x['day']<p.split,x['day']>=p.split)])
        if k in 'ABC':
            full='W' if k=='B' else 'V'
            extra[k].update(left=contrast(p,x,b[ref]),right=contrast(p,x,b[full]),
                            continuous=[v.sum()/100 for v in np.split(arr[k]['net']-arr[full]['net'],[p.split])])
    x,y=b['C'],b['U']
    origin={(v['episode'],v['j']):v for v in y if v['q'] and v['origin']==4}
    quote=size=other=0
    for v in x[(x['q']>0)&(x['origin']==3)]:
        r=origin.pop((v['episode'],v['j']),None)
        if r is None:
            other+=int(v['net'])
        else:
            assert r['day']==v['day'] and r['sell']==v['sell']
            q=int(min(r['q'],v['q']))
            delta=sum(charge(q,price(r['o'],cfg.bp)))-sum(charge(q,price(v['o'],cfg.bp)))
            quote+=delta
            size+=int(v['net']-r['net'])-delta
    other-=sum(int(v['net']) for v in origin.values())
    assert quote+size+other==x['net'].sum()-y['net'].sum()
    extra['C'].update(quote=quote/100,size=size/100,other=other/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,scaled=min(t['right']['scaled'])>0,
                continuous=min(t['continuous'])>0)


def power(k,s):
    return coverage(s,'DTUVW') and min(s['extra'][k]['repeats'])>=20

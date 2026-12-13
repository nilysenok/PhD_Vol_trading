# coding: utf-8
"""Native-only anchor and source-event teacher; one final monetary execution."""
import numpy as np
import pandas as pd
import cel_dannye as D
import cel_grid49 as G
import cel_grid46 as G46
import cel_grid13 as G13
import cel_sel12 as S12
import cel_sel22 as S22
import cel_sel46 as S46
import cel_sel47 as S47
import cel_sel48 as S48
import cel_unit44 as U
UnitRefusal48=S48.UnitRefusal48
validate_refusal48=S48.validate_refusal48
affine_native49=S48.affine_native48
CLOCK49='legacy-ownH4-source-bar-close-last-actual-H1-v1'

def _legacy_cache49(cache,mk):
    if cache is None:return None
    key=('legacy49',id(mk))
    if key not in cache:cache[key]=(mk,{})
    old,local=cache[key]
    if old is not mk:raise ValueError('book49 legacy cache market identity')
    return local

def _days(value):
    a=np.asarray(value)
    if a.ndim!=1 or a.dtype.kind!='M' or np.isnat(a).any():raise ValueError('teacher49 invalid day clock')
    d=a.astype('datetime64[D]')
    if not np.array_equal(a,d) or (np.diff(d)<np.timedelta64(0,'D')).any():raise ValueError('teacher49 non-daily/unordered clock')
    return d

def constituents49(h1_day,h4_day):
    h1,h4=_days(h1_day),_days(h4_day);last=[];days=[];i=0
    while i<len(h1):
        end=int(np.searchsorted(h1,h1[i],side='right'))
        for start in range(i,end,4):last.append(min(start+4,end)-1);days.append(h1[i])
        i=end
    if not np.array_equal(np.asarray(days,dtype='datetime64[D]'),h4):raise ValueError('teacher49 missing/inconsistent actual H1/H4 membership')
    return np.asarray(last,np.int64)

def membership49(h1,h4):
    """Exact unchanged pandas source aggregation, including skip-NaN semantics."""
    j=constituents49(h1.day,h4.day);n=len(h1.day);sizes=np.diff(np.r_[-1,j]);groups=np.repeat(np.arange(len(j)),sizes)
    frame={'group':groups};spec={}
    for key,how in (('o','first'),('h','max'),('l','min'),('c','last'),('v','sum')):
        left,right=getattr(h1,key,None),getattr(h4,key,None)
        if key=='v' and left is None and right is None:continue
        a,b=np.asarray(left),np.asarray(right)
        if a.shape!=(n,) or b.shape!=(len(j),) or a.dtype.kind not in 'fiu' or b.dtype.kind not in 'fiu':raise ValueError('teacher49 source aggregation shape '+key)
        frame[key]=a;spec[key]=(key,how)
    agg=pd.DataFrame(frame).groupby('group',sort=True).agg(**spec)
    for key in spec:
        if not np.array_equal(agg[key].to_numpy(),np.asarray(getattr(h4,key)),equal_nan=True):raise ValueError('teacher49 source H4 aggregation mismatch '+key)
    return j

def project_teacher49(h1_day,h4_day,raw,phase,safe):
    j=constituents49(h1_day,h4_day);n=len(h1_day);raw=S47._bool(raw,(n,));safe=S47._bool(safe,(n,));phase=np.asarray(phase)
    if phase.shape!=(n,) or phase.dtype.kind not in 'iu' or (safe&~raw).any() or (phase[~raw]!=0).any() or (phase[raw]<=0).any():raise ValueError('teacher49 original H1 phase/safe provenance')
    starts=raw&~np.r_[False,raw[:-1]] if n else raw
    if (np.diff(phase[starts])<=0).any() or (phase[1:][raw[1:]&raw[:-1]]!=phase[:-1][raw[1:]&raw[:-1]]).any():raise ValueError('teacher49 original phase reset/order')
    return {'j':j,'raw':raw[j].copy(),'phase':phase[j].copy(),'safe':safe[j].copy(),'mult':np.ones(len(j),np.float64)}

def teacher49(mk,t,cache=None):
    token=('teacher49',id(mk),t)
    if cache is not None and token in cache:
        old,value=cache[token]
        if old is not mk:raise ValueError('teacher49 market identity')
        return value
    h1,h4=mk.bars['H1'][t],mk.bars['H4'][t];membership49(h1,h4)
    descriptor=G.G48.all_by_name48()[G.S3H]
    states=S22.states22(mk,descriptor,_legacy_cache49(cache,mk))
    if t not in states:raise ValueError('teacher49 missing original H1 source state')
    raw=S47._bool(states[t][0],(len(h1.day),));mult=np.asarray(states[t][1],float)
    if mult.shape!=raw.shape or not np.array_equal(mult,np.ones(len(raw))):raise ValueError('teacher49 fixed f0 multiplier must be one')
    phase=np.where(raw,np.cumsum(raw&~np.r_[False,raw[:-1]]),0).astype(np.int64)
    safe=raw&U.phase_units44(raw,h1.day,t)
    result=project_teacher49(h1.day,h4.day,raw,phase,safe)
    result.update(h1_raw=raw,h1_phase=phase,h1_safe=safe)
    if cache is not None:cache[token]=(mk,result)
    return result

def anchor_native49(mk,pt,cache=None):
    if getattr(pt,'q49_a',0) not in (1,2) or pt.q49_r not in (0,1) or pt.q48_kind!='mix' or pt.q48_x!=2 or pt.q48_y!=1 or pt.o('top')!=3:raise ValueError('anchor49 descriptor')
    token=('anchor_native49',id(mk),pt.dv)
    if cache is not None and token in cache:
        old,result=cache[token]
        if old is not mk:raise ValueError('anchor49 market identity')
        return result
    # Exact desired portion of fixed A128. No standalone anchor financial guard.
    anchor=G.ANCHOR if pt.dv else G13.to_base13(G.ANCHOR)
    legacy=_legacy_cache49(cache,mk);states=S22.states22(mk,G.BASE,legacy);tk=[t for t in D.TICKERS if t in states]
    if not tk:raise ValueError('anchor49 no own bars')
    for t in tk:S48.validate_bars(mk.bars['H4'][t]);S48.validate_bars(mk.bars['D'][t])
    keys={t:S12.bar_keys(mk.bars['H4'][t]) for t in tk};grid=np.unique(np.concatenate(list(keys.values())))
    core={t:(S47._unit(mk,t,states[t][0]),np.asarray(states[t][1],float)) for t in tk}
    sig,mul=S47._on_grid(tk,keys,grid,core);monthly=S48.review48(mk,anchor,legacy);h1,p1,gate,order=S47._allocated(sig,mul,grid,monthly)
    new={};original={};events={};reasons={}
    for t in tk:
        q,m,why=S46.phase_result(mk,G46.make46('G46B',60,50),t,*states[t],legacy)
        detail={'qualifier':q,'qualifier_reason':why,'original_start':np.asarray(states[t][0],bool)&~np.r_[False,np.asarray(states[t][0],bool)[:-1]]}
        new[t]=(S47._unit(mk,t,q),m);original[t]=(q,m);events[t]=detail;reasons[t]=why
    ss,sm=S47._on_grid(tk,keys,grid,new);h2,p2,_,_=S47._allocated(ss,sm,grid,monthly)
    if ((h1|h2).sum(axis=1)>3).any():raise ValueError('anchor49 shared top3 union violation')
    native=affine_native49(p1,p2,2/3)
    internals={'tickers':tk,'keys':keys,'grid':grid,'held':[h1,h2],'books':[p1,p2],'native':native,
               'reviews':[monthly,monthly],'raw':{'core':states,'satellite':original},'original_core':states,
               'events':events,'reasons':reasons,'book_weights':[1-2/3,2/3]}
    pool=np.zeros(native.shape,bool)
    for k,row in enumerate(order):
        ids=row[:3];ids=ids[ids>=0];pool[k,ids]=gate[k,ids]
    result={'tickers':tk,'keys':keys,'grid':grid,'native':native,'common_mask':pool,'review':monthly,'internals':internals}
    if cache is not None:cache[token]=(mk,result)
    return result

def teacher_native49(safe,mask,r):
    safe=np.asarray(safe);mask=np.asarray(mask)
    if safe.ndim!=2 or safe.shape[1]!=17:raise ValueError('teacher49 grid shape')
    safe=S47._bool(safe,safe.shape);mask=S47._bool(mask,safe.shape)
    if type(r) is not int or r not in (0,1):raise ValueError('teacher49 budget mode')
    held=safe&mask;k=held.sum(axis=1)
    if (mask.sum(axis=1)>3).any():raise ValueError('teacher49 common pool exceeds three')
    weight=np.full(len(k),17/3,np.float64) if r==0 else S12.hold_weight(k,'S50',3)
    return weight[:,None]*held

def book_grid49(mk,pt,cache=None):
    if type(getattr(pt,'q49_a',None)) is not int or pt.q49_a not in (1,2) or type(pt.q49_r) is not int or pt.q49_r not in (0,1):raise ValueError('book49 descriptor')
    token=('book49',id(mk),pt.name)
    if cache is not None and token in cache:
        old,result=cache[token]
        if old is not mk:raise ValueError('book49 market identity')
        return result
    a=anchor_native49(mk,pt,cache);tk,keys,grid=a['tickers'],a['keys'],a['grid'];teacher={t:teacher49(mk,t,cache) for t in tk}
    safe,_=S47._on_grid(tk,keys,grid,{t:(z['safe'],z['mult']) for t,z in teacher.items()})
    heldT=safe&a['common_mask'];nT=teacher_native49(safe,a['common_mask'],pt.q49_r);nA=a['native'];alpha=pt.q49_a/3
    heldA=np.logical_or.reduce(a['internals']['held'])
    if ((heldA|heldT).sum(axis=1)>3).any():raise ValueError('book49 common top3 union violation')
    native=affine_native49(nA,nT,alpha);effective=S48._guard(mk,tk,keys,grid,native)
    rawT={t:(z['raw'],z['mult']) for t,z in teacher.items()}
    events={t:{'teacher_j':z['j'],'teacher_phase':z['phase'],'teacher_safe':z['safe'],'teacher_mult':z['mult']} for t,z in teacher.items()}
    reasons={t:np.where(z['raw']&~z['safe'],'unit_phase',np.where(z['safe'],'safe','flat')) for t,z in teacher.items()}
    result={'tickers':tk,'keys':keys,'grid':grid,'held':[heldA,heldT],'books':[nA,nT],'native':native,'effective':effective,
            'reviews':[a['review'],a['review']],'raw':{'anchor':a['internals']['raw']['core'],'teacher':rawT},
            'original_core':a['internals']['original_core'],'events':events,'reasons':reasons,'book_weights':[1-alpha,alpha],
            'anchor_internals':a['internals'],'teacher_source':teacher}
    if cache is not None:cache[token]=(mk,result)
    return result

def positions49(mk,pt,cache=None):
    z=book_grid49(mk,pt,cache)
    return {t:z['native'][np.searchsorted(z['grid'],z['keys'][t]),D.TICKERS.index(t)] for t in z['tickers']}

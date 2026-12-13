"""Independent engineering expectations from recovery PROTOCOL51ba only.
No producer recovery API or implementation has been read.
"""
import hashlib,json
from pathlib import Path
import numpy as np

BASE='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50'

def catalogue():
    out=[]
    for suffix in ('+dv',''):
        for fam,xx,yy in [('A',(1,2),(0,1)),('B',(10,20),(3,5)),('C',(2,3),(10,20))]:
            for x in xx:
                for y in yy:
                    token={'A':f'mx60q50a{x}of3r{y}','B':f'mc{x}r{y}b50','C':f'sr{x}q{y}t5b50'}[fam]
                    out.append((BASE.replace('+mf100e50','+'+token+'+mf100e50')+suffix,fam))
    return out

def digest(raw):return hashlib.sha256(raw).hexdigest()

def rows(raw):
    values=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if any(not isinstance(v,dict) for v in values):raise ValueError('ledger objects')
    return values

def events(raw,names,identity,allow_unfinished=False):
    ev=rows(raw);state={};order=[];terminal={}
    for r in ev:
        if set(r)!={'name','status','run_id','sourceSHA','inputSHA','reason','time_utc'}:raise ValueError('own event fixture schema')
        if any(r[k]!=identity[k] for k in ('run_id','sourceSHA','inputSHA')):raise ValueError('identity drift')
        if r['name'] not in names or not isinstance(r['time_utc'],str) or not r['time_utc'].endswith('Z'):raise ValueError('name/clock')
        name=r['name']
        if r['status']=='started':
            if name in state:raise ValueError('duplicate within real run')
            state[name]='started';order.append(name)
        elif r['status'] in ('completed','blocked_unit'):
            if state.get(name)!='started':raise ValueError('terminal before actual start')
            if r['status']=='blocked_unit':check_refusal(r['reason'])
            state[name]=r['status'];terminal[name]=r['status']
        else:raise ValueError('unrelated errors are not terminal completion')
    if order!=list(names[:len(order)]):raise ValueError('declared real attempt order')
    if not allow_unfinished and any(v=='started' for v in state.values()):raise ValueError('unfinished no normal selection')
    return dict(order=order,terminal=terminal,events=len(ev),unfinished=[n for n,s in state.items() if s=='started'])

def check_refusal(text):
    r=json.loads(text)
    if r.get('code')!='rsi_exit_unknown' or any(r.get(k) is not True for k in ('was_holding','first_event','seat_ok')):raise ValueError('typed neededness, not label')
    if type(r.get('timer_age')) is not int or not 0<=r['timer_age']<5:raise ValueError('known timer exit cannot be unit refusal')
    flags=r.get('used_valid')
    if not isinstance(flags,list) or not flags or any(type(v) is not bool for v in flags) or all(flags):raise ValueError('needed unknown used pair')
    return True

def composite(old_raw,new_raw,sealed_old_sha,old_identity,new_identity,native_names,dependency_old,dependency_new,data_old,data_new):
    declared=catalogue();names=[n for n,_ in declared];reuse=names[:8];remaining=names[8:]
    if digest(old_raw)!=sealed_old_sha:raise ValueError('old17 cannot be rewritten')
    a=events(old_raw,names[:9],old_identity,True)
    if a['events']!=17 or a['order']!=names[:9] or a['unfinished']!=[names[8]] or a['terminal']!={n:'completed' for n in reuse}:raise ValueError('honest failed ninth preserved')
    if dependency_old!=dependency_new or not dependency_old or data_old!=data_new:raise ValueError('reuse needs unchanged A/B dependency graph and data')
    b=events(new_raw,remaining,new_identity)
    if b['order']!=remaining or b['events']!=32:raise ValueError('exact16 real terminal attempts required')
    completed=reuse+[n for n in remaining if b['terminal'][n]=='completed']
    if native_names!=completed:raise ValueError('only genuine successes, original order')
    starts=len(a['order'])+len(b['order']);distinct=set(a['order'])|set(b['order'])
    families={}
    for fam in ('A','B','C'):
        full=all(n in completed for n,f in declared if f==fam)
        families[fam]={'eligible_to_evaluate':full,'K': 'KNOWN' if full else None}
    return dict(physical_events=a['events']+b['events'],actual_starts=starts,distinct=len(distinct),total_attempts=2729+starts,reused=8,new_real=16,failed_old_attempts=[names[8]],native_successes=len(completed),families=families)

def actual_counter(old_raw,new_raw):
    # Failed recovery is counted at its actual prefix, never pre-granted16.
    a=rows(old_raw);b=rows(new_raw)
    started=[r['name'] for r in a+b if r['status']=='started']
    return dict(actual_starts=len(started),distinct=len(set(started)),total_attempts=2729+len(started))

def check_copies(old_root,new_root,mapping):
    old_root=Path(old_root).resolve();new_root=Path(new_root).resolve();seen=set()
    if old_root==new_root:raise ValueError('old output immutable, exclusive OUT required')
    for row in mapping:
        src=Path(row['source']).resolve();dst=Path(row['target']).resolve()
        if not src.is_relative_to(old_root) or not dst.is_relative_to(new_root) or dst in seen or src==dst:raise ValueError('resolved copy path/alias/duplicate')
        seen.add(dst)
        if src.relative_to(old_root)!=dst.relative_to(new_root):raise ValueError('same saved artifact path required')
        if digest(src.read_bytes())!=row['sha256'] or digest(dst.read_bytes())!=row['sha256']:raise ValueError('sealed copy bytes differ')
    return len(seen)

def check_wides(close,next_):
    for w in (close,next_):
        original=np.asarray(w['dates']);ds=original.astype('datetime64[D]');mask=np.asarray(w['mask'])
        if original.ndim!=1 or not len(original) or not np.array_equal(original,ds):raise ValueError('original clock must equal daily midnight, no truncation')
        if np.isnat(ds).any() or np.any(ds[1:]<=ds[:-1]) or ds[-1]>=np.datetime64('2021-12-31'):raise ValueError('bounded ordered dates')
        if mask.dtype.kind!='b' or mask.shape!=(len(ds),17):raise ValueError('actual native mask')
        if w['scale']!=17/3 or not np.isfinite(w['scale']):raise ValueError('old nominal scale')
        for name in ('position','gross','cost','entries'):
            a=np.asarray(w[name],float)
            if a.shape!=mask.shape or not np.isfinite(a).all():raise ValueError('finite native value/shape')
    if not np.array_equal(close['dates'],next_['dates']):raise ValueError('two native clocks differ')
    return True

class ReuseMoneyGuard:
    def __init__(self):self.reuse={n for n,_ in catalogue()[:8]};self.calls=[]
    def call(self,name,kind):
        if name in self.reuse and kind in ('R13.wides13','R13.wides_on','native_save','M.bar_series'):
            raise PermissionError('reuse8 denies new money/model/native save')
        self.calls.append((name,kind))

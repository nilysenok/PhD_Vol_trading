"""K667. Competing first responses in a finite prefix. No forecasts."""
from collections import Counter,defaultdict
from math import fsum,nan
import numpy as np
from .joint614 import BREAK

T=44
J=(2,6,23)


def indicators(frame,axis,names):
    states=np.full((len(axis),len(names)),-1,dtype=int)
    for i,name in enumerate(names):
        rows=frame.loc[frame.ticker.eq(name)]
        day=rows.date.to_numpy('datetime64[D]')
        q=rows.rv.to_numpy(float)
        if len(day)<=22:
            continue
        if (day[1:]<=day[:-1]).any() or np.max(q)*1.e12>=2**57:
            raise ValueError('ordering or scale')
        good=(q>0.)&~((name=='IRAO')&(day==BREAK))
        seen=np.lib.stride_tricks.sliding_window_view(good,23).all(axis=1)
        v=np.rint(q*1.e12).astype(np.int64)
        span=np.lib.stride_tricks.sliding_window_view(v,23)
        I=22*span[:,22]>span[:,:22].sum(axis=1)
        states[axis.searchsorted(day[22:][seen]),i]=I[seen]
    return states


def breadth(states):
    missing=states<0
    known=(missing.sum(axis=1,keepdims=True)-missing.astype(int))==0
    high=(states==1).astype(int)
    return np.where(known,high.sum(axis=1,keepdims=True)-high>=8,-1)


def observe(axis,states,names,horizon=T):
    pulses=breadth(states)
    episodes=[]
    counts=Counter()
    for i,name in enumerate(names):
        prev=-1
        e=None
        for d,I,B in zip(axis,states[:,i],pulses[:,i]):
            if I<0 or B<0:
                if e:
                    e['status']='gap'
                    e=None
                prev=-1
                continue
            begin=B==1 and prev==0
            prev=B
            if e:
                e['a']+=1
                e['last']=str(d)
                if begin:
                    e['status']='replace'
                elif I:
                    if not e['L']:
                        e['L']=e['a']
                    e['D']+=1
                elif e['L']:
                    e['status']='exit'
                if e['status']!='right':
                    e=None
                elif e['a']==horizon:
                    e['status']='limit'
                    e=None
            if begin and I:
                counts[name]+=1
            if begin and not I:
                e=dict(ticker=name,origin=str(d),last=str(d),a=0,L=0,D=0,status='right')
                episodes.append(e)
    return episodes,counts


def outcome(e,k):
    if k==e['a'] and e['status'] in ('exit','replace'):
        return e['status']
    return 'start' if e['L']==k else 'stay'


def bounds(e,j,horizon=T):
    a,l,m=e['a'],e['L'],e['D']
    if not 1<=j<=horizon:
        raise ValueError('position')
    censored=e['status'] in ('right','gap')
    active=int(l>0 and l<=j<l+m)
    start=int(l==j)
    if censored and j>a:
        return 0,int(l==0),0,1,0,1./(j-l+1) if l else 1.
    lo=active/(horizon-l+1 if censored else max(1,m))
    return start,start,active,active,lo,active/max(1,m)


def curve(events,weighted):
    rem=1.
    for k in range(1,T+1):
        pool=events[k,'W']
        dates=Counter(e['origin'] for e in pool)
        denom=len(dates) if weighted else len(pool)
        if not denom:
            p=b=t=conditional=nan
            opening=replace=rem=0. if rem==0. else nan
        else:
            def freq(action):
                return fsum(1./dates[e['origin']] if weighted else 1. for e in pool
                            if outcome(e,k)==action)
            first,repeat,waiting=map(freq,('start','replace','stay'))
            p,b,t=first/denom,repeat/denom,waiting/denom
            if abs(p+b+t-1)>1.e-13:
                raise ValueError('mass')
            conditional=first/(first+waiting) if first+waiting>0 else nan
            opening,replace=rem*p,rem*b
            rem*=t
        yield dict(k=k,weight='date' if weighted else 'row',p=p,b=b,t=t,
                   conditional=conditional,first=opening,replacement=replace,left=rem)


def summarize(axis,names,episodes,joint):
    out={k:[] for k in ['episodes','counts','risks','bounds','hazard']}
    out['episodes']=episodes
    loc={str(d):i for i,d in enumerate(axis)}
    for name in [*names,'ALL']:
        group=episodes if name=='ALL' else [e for e in episodes if e['ticker']==name]
        events=defaultdict(list)
        row=dict(ticker=name,simultaneous=sum(joint.values()) if name=='ALL' else joint[name],
                 episodes=len(group),origins=len(set(e['origin'] for e in group)))
        for state in ('W','live'):
            for status in ('gap','right','replace','exit','limit'):
                row[state+'_'+status]=sum(e['status']==status and
                    (e['L']>0)==(state=='live') for e in group)
        out['counts'].append(row)
        for e in group:
            assert loc[e['last']]==loc[e['origin']]+e['a']
            for k in range(1,e['a']+1):
                state='live' if 0<e['L']<k else 'W'
                events[k,state].append(e)
        support=[]
        for k in range(1,T+1):
            for state in ('W','live'):
                pool=events[k,state]
                actions=Counter(outcome(e,k) for e in pool)
                dates={loc[e['origin']] for e in pool}
                nex={axis[i+k] for i in dates}
                if state=='W':
                    support.append(len(dates))
                out['risks'].append(dict(ticker=name,k=k,state=state,n=len(pool),origins=len(dates),
                    dates=len(nex),**{r:actions[r] for r in ('stay','start','replace','exit')}))
        for j in J:
            raw=np.asarray([bounds(e,j) for e in group])
            mean=raw.mean(axis=0) if len(group) else np.full(6,nan)
            n_first=len({e['origin'] for e in group if e['L']==j})
            n_live=len({e['origin'] for e in group if e['L']>0 and e['L']<=j<e['L']+e['D']})
            out['bounds'].append(dict(ticker=name,h=j-1,min_origins=min(support[:j]),
                first_dates=n_first,live_dates=n_live,wait_ok=int(min(support[:j]+[n_first])>=2),
                live_ok=int(n_live>=2),**dict(zip('start_lo start_hi live_lo live_hi mass_lo mass_hi'.split(),mean))))
        for equal in (False,True):
            out['hazard'].extend(dict(ticker=name,**z) for z in curve(events,equal))
    return out

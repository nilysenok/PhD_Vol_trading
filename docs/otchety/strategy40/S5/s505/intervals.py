"""Independent half-open interval solver per ticker. No call to the event implementation."""
from bisect import bisect_left
from datetime import datetime
from conditional.independent05 import start
from conditional.intervals05 import request
from s505.schema import Intent,Outcome


def resolve(own,signals,nights,name,lag=2):
    times=sorted(own)
    queue=[]
    for d in nights:
        e=request(d)
        queue.append(Intent('NIGHT',e.known,e.target,e.expires,e.due))
    for d,q in signals.items():
        k=q.f.t
        if k:
            b1,b2=start(d,k+1+lag),start(d,k+11+lag)
            queue.append(Intent('FIRST',start(d,k+1),b1,b1,start(d,k+7),start(d,k+2)))
            queue.append(Intent('AGAIN',start(d,k+12),b2,b2,start(d,45)))
    if len({q.known for q in queue})!=len(queue):
        raise ValueError('repeated decision')
    free=settled=datetime.min
    last=None
    proposals={}
    answers={}
    for order in sorted(queue,key=lambda r:r.known):
        time=order.known
        d=time.date()
        first=order.kind=='FIRST'
        repeat=order.kind=='AGAIN'
        night=order.kind=='NIGHT'
        s=None if night else signals[d]
        which=''
        impediments=[]
        if repeat:
            key=proposals[d]
            earlier=answers[key]
            if earlier.activation=='CANCEL' and earlier.release<time:
                which='X'
            elif earlier.exit==key.due and key.due<time:
                which='Y'
            else:
                impediments.append('NO_STATE')
            if s.f.missing!=0:
                impediments.append('INCOMPLETE')
        if settled>=time:
            impediments.append('RESERVED')
        if free>=time:
            impediments.append('OCCUPIED')
        if night and d==last:
            impediments.append('NIGHT_LOCK')
        if not night and ((s.f.bans>>(3 if first else 14))%2):
            impediments.append('BAN_DECISION')
        if first:
            proposals[d]=order
        if impediments:
            answers[order]=Outcome(impediments[0],state=which,obstacles='|'.join(impediments))
            continue
        if repeat and name not in (s.x if which=='X' else s.y):
            answers[order]=Outcome('FILTER',state=which)
            continue
        phase=''
        if first:
            phase='NO_CONFIRM' if s.f.missing&16 else 'BAN_CONFIRM' if s.f.bans&16 else s.f.phase
            if phase!='CONFIRM':
                settled=order.confirm
                answers[order]=Outcome(phase,activation=phase,release=settled,accepted=True)
                continue
        j=bisect_left(times,order.target)
        if j==len(times) or (times[j]>=order.expires if night else times[j]>order.target):
            settled=order.expires
            answers[order]=Outcome('EXPIRED',activation=phase,release=settled,state=which,accepted=True)
            continue
        settled=times[j]
        if own[settled].forbidden:
            answers[order]=Outcome('BAN',activation=phase,release=settled,state=which,accepted=True)
            continue
        k=bisect_left(times,order.due)
        stop=times[k] if k<len(times) else None
        free=stop or datetime.max
        if night and stop:
            last=stop.date()
        why=('CENSORED' if not stop else 'CLOSED' if stop==order.due else
             'FORCED_OVERNIGHT' if not night and stop.date()>d else 'LATE_EXIT')
        answers[order]=Outcome(why,settled,stop,phase,settled,state=which,accepted=True)
    return answers

"""Chronological implementation. The decision stage precedes opens at a shared instant."""
from dataclasses import astuple
from conditional.schedule05 import address
from conditional.rights05 import evening
from r05_adapter import require
from s505.schema import Intent,Outcome


def play(own,signals,nights,name,lag=2):
    todo={}
    for d,signal in signals.items():
        t=signal.f.t
        if not t:
            continue
        target=address(d,t+1+lag)
        first=Intent('FIRST',address(d,t+1),target,target,address(d,t+7),address(d,t+2))
        target=address(d,t+11+lag)
        again=Intent('AGAIN',address(d,t+12),target,target,address(d,45))
        for q in (first,again):
            todo[q]=signal
    for d in nights:
        e=Intent('NIGHT',*astuple(evening(d))[1:])
        require(e not in todo,'duplicate evening')
        todo[e]=None
    calendar=set(own)
    intent={}
    for q in todo:
        require(q.known not in intent and q.known<q.target<=q.expires<q.due,'clock clash')
        intent[q.known]=q
        calendar.update((q.known,q.expires))
        if q.confirm:
            calendar.add(q.confirm)
    pending=held=last_night=None
    state={}
    out={}
    for tick in sorted(calendar):
        if tick in intent:
            q=intent[tick]
            d=tick.date()
            signal=todo[q]
            kind=q.kind
            reasons=[]
            status=''
            if kind=='AGAIN':
                status=state.get(d,'')
                if not status:
                    reasons.append('NO_STATE')
                if signal.f.missing:
                    reasons.append('INCOMPLETE')
            if pending:
                reasons.append('RESERVED')
            if held:
                reasons.append('OCCUPIED')
            if kind=='NIGHT' and d==last_night:
                reasons.append('NIGHT_LOCK')
            if signal and signal.f.bans&(8 if kind=='FIRST' else 1<<14):
                reasons.append('BAN_DECISION')
            if reasons:
                out[q]=Outcome(reasons[0],state=status,obstacles='|'.join(reasons))
            elif kind=='AGAIN' and not signal.rule(name,status):
                out[q]=Outcome('FILTER',state=status)
            else:
                pending=q
                out[q]=Outcome('PENDING',state=status,accepted=True)
        if pending and pending.confirm==tick:
            f=todo[pending].f
            record=out[pending]
            if f.phase=='MISSING':
                record.activation='NO_CONFIRM'
            elif f.bans&16:
                record.activation='BAN_CONFIRM'
            else:
                record.activation=f.phase
            if record.activation!='CONFIRM':
                record.result=record.activation
                record.release=tick
                if record.result=='CANCEL':
                    state[tick.date()]='X'
                pending=None
        bar=own.get(tick)
        if bar is not None and held and tick>=held.due:
            row=out[held]
            row.exit=tick
            row.result='CLOSED' if tick==held.due else 'LATE_EXIT'
            if held.kind=='NIGHT':
                last_night=tick.date()
            elif held.known.date()!=tick.date():
                row.result='FORCED_OVERNIGHT'
            elif held.kind=='FIRST' and tick==held.due:
                state[tick.date()]='Y'
            held=None
        if pending and tick>=pending.target:
            row=out[pending]
            if bar is not None and (pending.kind!='NIGHT' or tick<pending.expires):
                if bar.forbidden:
                    row.result='BAN'
                else:
                    require(not held,'double position')
                    held=pending
                    row.entry=tick
                    row.result='CENSORED'
            elif tick>=pending.expires:
                row.result='EXPIRED'
            else:
                continue
            row.release=tick
            pending=None
    require(len(out)==len(todo) and not pending,'missing terminal')
    return out

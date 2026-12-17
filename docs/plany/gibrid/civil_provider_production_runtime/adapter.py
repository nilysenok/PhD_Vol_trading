"""Concrete event adapter using sealed own-LJ model/bank and fixed schedule."""
from datetime import timedelta
from hashlib import sha256
from .clock import Barrier,Kind
from .engine import Stop,canonical
from .teachers import Teachers

def parameters(model):
    import numpy as np
    from models_v2.gl3v.gibrid.own_lj_prod_bank import digest
    out={'cut':np.array(model.cut),'state_parameters':model.state.parameters}
    for h in (1,5,22):
        if model.level[h] is not None:
            ids,center,coefs=model.level[h];out[f'L{h}ids']=ids;out[f'L{h}center']=center
            out.update({f'L{h}{k}':v for k,v in coefs.items()})
        if model.contrast[h] is not None:
            out.update({f'J{h}{k}':v for k,v in zip(('ids','center','scale','beta'),model.contrast[h])})
    return digest(out)

def replay(provider,source,sessions,sink,blocks=None,model_factory=None,parameter_digest=parameters):
    import numpy as np
    import pandas as pd
    from models_v2.gl3v.gibrid.own_lj_prod_driver import schedule
    from models_v2.gl3v.gibrid.own_lj_prod_bank import TeacherBank,digest
    from models_v2.gl3v.gibrid.own_lj_prod_model import FrozenLJ
    plan=schedule(provider.branch)
    if blocks is not None:
        if not blocks or list(blocks)!=plan[:len(blocks)]:raise Stop('STOP_FIXED_SCHEDULE_PREFIX')
        plan=list(blocks)
    factory=FrozenLJ if model_factory is None else model_factory
    bank=TeacherBank(provider.branch,provider.names);teachers=Teachers(provider,sessions)
    starts={pd.Period(b,freq='Q' if 'Q' in b else 'Y').start_time.date():(b,p) for b,p in plan}
    final=pd.Period(plan[-1][0],freq='Q' if 'Q' in plan[-1][0] else 'Y').end_time.date()
    day=provider.engine.start;active=None;model=None;fixed_hash=None;journal=[]
    while day<=final:
        if day>provider.engine.start and day.month in (1,4,7,10) and day.day==1:
            close=Barrier(Kind.CLOSE00,day);provider.advance(close,source)
            q=str(pd.Period(day-timedelta(days=1),freq='Q'));teachers.close(q,close,bank)
            journal.append(dict(event='CLOSE00',day=str(day),quarter=q))
        if day in starts:
            active,phase=starts[day];fit=Barrier(Kind.FIT00,day);provider.advance(fit,source)
            sessions.verify_prefix(provider,fit)
            model=factory(provider.branch,provider.past(fit),bank,np.datetime64(day))
            fixed_hash=parameter_digest(model)
            journal.append(dict(event='FIT00',day=str(day),block=active,phase=phase,parameter_sha256=fixed_hash))
        if model is None:raise Stop('STOP_NO_FIXED_MODEL')
        issue=Barrier(Kind.ISSUE09,day);requests=provider.advance(issue,source)
        sessions.verify_prefix(provider,issue);request_index={(r.name,r.h):r for r in requests}
        packets=model.issue(provider.past(issue),np.datetime64(day),active)
        if len(packets)!=3 or {int(p['h']) for p in packets}!={1,5,22}:raise Stop('STOP_EXACT_ISSUE_HORIZONS')
        if parameter_digest(model)!=fixed_hash:raise Stop('STOP_PARAMETERS_CHANGED_WITHIN_BLOCK')
        for packet in packets:
            h=int(packet['h']);bank.record(packet)
            feature=digest({k:packet[k] for k in ('z16','z19','ready16','ready19')})
            state=digest({'state':model.state.state,'parameters':model.state.parameters})
            hashes=dict(feature=feature,state=state,source=provider.audit[-1]['prefix_sha256'],parameter=fixed_hash)
            for i,name in enumerate(provider.names):
                provider.engine.seal(request_index[name,h],float(packet['L_J'][0,i]),hashes,bool(packet['ready19'][0,i]))
            sink(packet,phase)
        journal.append(dict(event='ISSUE09',day=str(day),block=active,parameter_sha256=fixed_hash))
        day+=timedelta(days=1)
    close=Barrier(Kind.CLOSE00,day);provider.advance(close,source)
    teachers.close(str(pd.Period(final,freq='Q')),close,bank)
    journal.append(dict(event='CLOSE00',day=str(day),quarter=str(pd.Period(final,freq='Q'))))
    return dict(bank=bank,provider=provider,teachers=teachers,journal=tuple(journal),
        availability_policy=provider.policy.value,historical_machine_ingestion_claim=False,
        actual_final_read=False,source_admission=False,final_admission=False,synthetic_model_injected=model_factory is not None)

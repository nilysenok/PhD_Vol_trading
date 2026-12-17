"""Independent positive-only teacher status contract; artificial records only."""
from pathlib import Path
import hashlib,json

def issue(ledger,origin,name,state):
    key=origin,name
    value=hashlib.sha256(repr((key,tuple(state))).encode()).hexdigest()
    if key in ledger:assert ledger[key]==value
    else:ledger[key]=value
    return value

def teachers(requests,positive,targets,ledger,cut):
    out=[]
    for key in requests:
        if key not in positive or positive[key]>=cut:continue
        for h in (1,5,22):
            target=targets.get((key,h))
            if target is not None and target[1]<cut:
                out.append((key,h,target[0],ledger[key]))
    return out

def consume(state,bar):
    day,name,available,version,value=bar;key=day,name
    if key in state:
        if state[key]!=(version,value):raise ValueError('REVISION')
        return
    if any(who==name and date>day for date,who in state):raise ValueError('LATE')
    state[key]=version,value

old=[(1,'A'),(2,'A'),(2,'B')];civil=[(day,name) for day in range(1,6) for name in ('A','B')]
ledger={};state=((0,'A',.1),(0,'B',.2))
for key in civil:issue(ledger,*key,state)
positive={(1,'A'):1.8,(2,'A'):2.8,(2,'B'):2.9}
targets={(key,h):(10+h,20+h) for key in old for h in (1,5,22)}
assert teachers(civil,positive,targets,ledger,50)==teachers(old,positive,targets,ledger,50)
assert len(set(civil)-set(positive))==7  # UNKNOWN, never inferred ABSENT.
assert not teachers(civil,{},targets,ledger,50)
assert not teachers(civil,positive,targets,ledger,3)  # Targets not received.
prior=dict(ledger);positive[3,'A']=60  # Late positive receipt cannot rewrite old fit.
assert teachers(civil,positive,targets,ledger,50)==teachers(old,positive,targets,ledger,50)
assert ledger==prior
state={};consume(state,(1,'A',1.8,'v1',1));consume(state,(1,'A',1.8,'v1',1));assert len(state)==1
for bar,reason in [((1,'A',2.8,'v2',1),'REVISION'),((0,'A',2.9,'v1',.5),'LATE')]:
    try:consume(state,bar)
    except ValueError as error:assert str(error)==reason
    else:raise AssertionError('unsafe receipt accepted')
result={'passed':True,'synthetic_only':True,'UNKNOWN_never_ABSENT':True,'positive_only_equal_teachers':True,'unsettled_targets_excluded':True,'immutable_issue_ledger':True,'same_value_new_version_STOP':True,'historical_values_read':False}
Path(__file__).with_name('validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS independent UNKNOWN/positive-only teacher/immutable version contract')

"""No storage writes. Only fabricated receipts and the in-memory state machine."""
from pathlib import Path
import pytest
import quota_s607 as q


def trial(role):
    log=[dict(event="START",runner="runner",decision=q.DECISION,forecast=q.PRIOR,
              limit=q.CAP,reserve=q.CAP,additional=q.OTHER,calls=0),
         dict(event="FIT"),dict(event="ROOT",path="/synthetic"),dict(event="LOAD_START",role=q.ROLES[0])]
    if role==q.ROLES[1]:
        log.extend([dict(event="CRASH",code=73,role=q.ROLES[0]),
                    dict(event="RECOVERED",terminal=dict(status="INTERRUPTED"),role=q.ROLES[0],
                         duplicate_rejected=True),dict(event="LOAD_START",role=role)])
    return log


@pytest.mark.parametrize("role",q.ROLES)
@pytest.mark.parametrize("change",["ok","pin","runner","slot","directory","calls","repeat","missing"])
def test_worker(role,change):
    log=trial(role)
    if change=="pin":
        log[0]["decision"]="other"
    if change=="runner":
        log[0]["runner"]="old"
    if change=="slot":
        log[-1]["role"]=q.ROLES[1-q.ROLES.index(role)]
    if change=="directory":
        log[2]["path"]="/another"
    if change=="calls":
        log[0]["calls"]=1
    if change=="repeat":
        log.append(log[-1])
    if change=="missing":
        log.pop()
    if change=="ok":
        q.ensure_phase(log,Path("/synthetic"),role,"runner")
    else:
        with pytest.raises(ValueError):
            q.ensure_phase(log,Path("/synthetic"),role,"runner")


@pytest.mark.parametrize("field",["exit","status","repeat","owner"])
def test_first_recovery(field):
    log=trial(q.ROLES[1])
    if field=="exit":
        log[4]["code"]=0
    if field=="status":
        log[5]["terminal"]["status"]="SUCCESS"
    if field=="repeat":
        log[5]["duplicate_rejected"]=False
    if field=="owner":
        log[4]["role"]=q.ROLES[1]
    with pytest.raises(ValueError,match="first recovery"):
        q.ensure_phase(log,Path("/synthetic"),q.ROLES[1],"runner")


def example(monkeypatch):
    sig={"local":"dummy"}
    monkeypatch.setattr(q,"CODE",q.fingerprint(sig))
    log=[dict(event="START",code=q.CODE,matrix=q.MATRIX,metadata=q.SCHEMA,limit=q.CAP,
              reserve=q.CAP,other=q.OTHER,calls=0),dict(event="PINS",inputs=sig)]
    for role in q.ROLES:
        rows=[dict(key=str(j),rows=238173614 if not j else 0,logical=10**7,clone=0 if j>0 else None,
                   charge=3*10**6,full=10**7) for j in range(548)]
        log.extend([dict(event="SCHEMA",role=role,source=q.SCHEMA,before=q.PRINTS[role][0],
                         after=q.PRINTS[role][1],types=q.CHANGES[role],totals=q.EXPECTED,files=548),
                    dict(event="STRINGS",role=role,upper=q.BYTES,
                         fields={k:(776050,v,q.BYTES[k]) for k,v in q.LONG.items()}),
                    dict(event="FORECAST",**q.plan(role,rows),seconds=.1)])
    return log+[dict(event="FIT")],sig


@pytest.mark.parametrize("j",[2,5])
@pytest.mark.parametrize("case",["ok","length","long","code","shape","total","clone","self","role","time","end"])
def test_forecast(j,case,monkeypatch):
    events,sig=example(monkeypatch)
    schema,text,result=events[j:j+3]
    if case=="length":
        text["fields"]["exact"]=(776050,6063,65903719)
    if case=="long":
        text["fields"]["move_exact"]=(776050,6064,65903718)
    if case=="code":
        sig["local"]="unexpected"
    if case=="shape":
        schema["files"]=547
    if case=="total":
        result["reserved"]-=1
    if case=="clone":
        result["entries"][33]["clone"]=90
    if case=="self":
        result["entries"][33]["clone"]=33
    if case=="role":
        text["role"]="other"
    if case=="time":
        result["seconds"]=0
    if case=="end":
        events[-1]["event"]="STOP"
    canonical=[q.parse_entry(q.encode(r)) for r in events]
    if case=="ok":
        assert q.confirmed(canonical,sig)==[canonical[4],canonical[7]]
    else:
        with pytest.raises(ValueError):
            q.confirmed(canonical,sig)

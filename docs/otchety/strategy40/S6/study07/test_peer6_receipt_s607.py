"""Fictitious events, no access to the saved receipt."""
import pytest
import peer6_receipt_s607 as x


def fake(monkeypatch):
    monkeypatch.setattr(x,"CODE",x.sha(x.pack(dict(dummy=True))))
    events=[dict(event="START",role="author",calls=0,synthetic=x.PIN,binding=x.BINDING,limit=x.MAX,
                 reserve=5*x.GIB,code=dict(dummy=True))]
    for label in x.LABELS:
        events.extend([dict(event="SUBSET",role="author",files=283,pin="1"*64,label=label),
                       dict(event="BOUND",role="author",count=283,calls=0)])
        for p in x.PATHS:
            events.extend([dict(event=tag,name=p) for tag in ("BEGIN","DONE")])
        events.extend([dict(event="CONFIRMED",label=label,files=51,parquet=1000,bytes=1000,
                            headers={k:["first","second"] for k in x.ALL}),
                       dict(event="AUDIT",label=label,worst_fraction="1e-14",checks=60,blocked=x.FIELDS,rounded=[])])
    files={k:dict(rows=x.SIZES.get(k,0),bytes=123,sha="1"*64) for k in x.ALL}
    files["hours"]["rows"]=66366-sum(r["rows"] for r in files.values())
    events.extend([dict(event="SEALED",files=files,label="matrix_01"),dict(event="PASS",calls=0,parquet=3000,csv=3000)])
    return events


def test_audit(monkeypatch):
    result=x.audit(fake(monkeypatch))
    assert result["variants"]==51 and result["rejected"]==57


@pytest.mark.parametrize("event,label,new",[
  ("START","role","independent"),("START","binding",""),("START","calls",1),
  ("SUBSET","files",282),("BOUND","count",284),("BEGIN","name","bad"),
  ("DONE","name","E_C"),("CONFIRMED","headers",{}),("CONFIRMED","bytes",0),
  ("AUDIT","blocked",[]),("AUDIT","worst_fraction","NaN"),("AUDIT","worst_fraction","2.1e-12"),
  ("AUDIT","checks",0),("SEALED","label","cash_01"),("PASS","calls",1),("PASS","parquet",1)])
def test_mutations(monkeypatch,event,label,new):
    events=fake(monkeypatch)
    next(r for r in events if r["event"]==event)[label]=new
    with pytest.raises(ValueError):
        x.audit(events)

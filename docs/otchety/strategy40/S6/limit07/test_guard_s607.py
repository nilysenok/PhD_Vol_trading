"""Fictional bars and certificates only. No project data or receipts are loaded."""
from datetime import datetime,time,timedelta
import pytest
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import guard_s607 as g
import service_s607 as s
import deadlines_s607 as d


def after(day,n):
    while n:
        day+=timedelta(days=1)
        if day.weekday()<5:
            n-=1
    return datetime.combine(day.date(),time(10))


def sample(day=datetime(2018,12,31,12,40),symbol="AFLT",name="A",n=6,marked=False):
    return dict(path=name,ticker=symbol,entry=day,stop=after(day,n),marked=marked,sixth=after(day,6),
                days=n,over6=n>6,delayed=n>6)


def dump(rows):
    sink=pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows),sink)
    return sink.getvalue().to_pybytes()


def audit(rows):
    return d.evaluate(d.decode(dump(rows),len(rows)),len(rows))


@pytest.mark.parametrize("weekday,shift",enumerate([8,8,8,8,10,9,8]))
@pytest.mark.parametrize("marked",[True,False])
@pytest.mark.parametrize("ns",[-1,0,1])
def test_tick(weekday,shift,marked,ns):
    start=datetime(2018,12,31,18,20)+timedelta(days=weekday)
    r=sample(start,name="REF",marked=marked)
    assert (r["sixth"].date()-start.date()).days==shift
    # Native ns, M10 and Python us boundaries are exercised independently.
    r["stop"]=pd.Timestamp(r["sixth"])+pd.Timedelta(ns,unit="ns")
    raw=pa.Table.from_pandas(pd.DataFrame([r]),preserve_index=False)
    sink=pa.BufferOutputStream()
    pq.write_table(raw,sink)
    row=dict(r,delayed=ns>0)
    if ns>0:
        with pytest.raises(ValueError,match="flags"):
            d.evaluate(d.decode(sink.getvalue().to_pybytes(),1),1)
    raw=pa.Table.from_pandas(pd.DataFrame([row]),preserve_index=False)
    sink=pa.BufferOutputStream()
    pq.write_table(raw,sink)
    stats=d.evaluate(d.decode(sink.getvalue().to_pybytes(),1),1)
    t=stats["total"]
    assert t["before"]==(ns<0) and t["equal"]==(ns==0) and t["delayed"]==(ns>0)
    assert t["marked_equal"]==(marked and ns==0) and t["marked_late"]==(marked and ns>0)
    if ns>0:
        assert t["over6"]==0 and t["sixth_late"]==1
        with pytest.raises(ValueError,match="STOP"):
            d.enforce(stats)
    else:
        d.enforce(stats)


@pytest.mark.parametrize("marked",[True,False])
@pytest.mark.parametrize("delta",[-600,-.000001,0,.000001,600])
def test_minute(marked,delta):
    row=sample(marked=marked)
    row["stop"]+=timedelta(seconds=delta)
    row["delayed"]=delta>0
    z=audit([row])["total"]
    assert (z["equal"],z["late_by_time_only"])==(delta==0,delta>0)


def test_weekend_after_sixth():
    fri=sample(datetime(2020,1,2,12,40))
    assert fri["sixth"].weekday()==4
    stats=audit([dict(fri,stop=fri["sixth"]+timedelta(days=1),delayed=True)])
    assert stats["total"]["late_by_time_only"]==1 and not stats["total"]["over6"]
    with pytest.raises(ValueError,match="STOP"):
        d.enforce(stats)


@pytest.mark.parametrize("mark",[True,False])
@pytest.mark.parametrize("n",[1,5,6,7,251,252,253])
def test_seven(mark,n):
    stats=audit([sample(n=n,marked=mark)])
    assert stats["total"]["over6"]==(n>6)
    if n>6:
        with pytest.raises(ValueError):
            d.enforce(stats)
    else:
        d.enforce(stats)


@pytest.mark.parametrize("field",d.FIELDS)
@pytest.mark.parametrize("missing",["absent","null","mixed"])
def test_missing(field,missing):
    row=sample()
    if missing=="absent":
        del row[field]
    else:
        row[field]=None
    with pytest.raises(ValueError):
        audit([sample(symbol="MOEX"),row] if missing=="mixed" else [row])


@pytest.mark.parametrize("key,x",[("days",True),("days",6.),("days",7),("over6",0),("over6",True),
                                    ("marked","no"),("delayed",True),("ticker","OTHER"),("path","CTRL"),
                                    ("stop",datetime(2018,1,1)),("entry",datetime(2014,12,30)),
                                    ("sixth",datetime(2019,1,8,10,1)),("entry",pd.NaT),
                                    ("stop",pd.Timestamp("2019-01-08 10:00",tz="UTC"))])
def test_unknown(key,x):
    with pytest.raises(ValueError):
        d.validate(dict(sample(),**{key:x}))


def test_population():
    with pytest.raises(ValueError):
        d.inspect([],0)
    with pytest.raises(ValueError):
        d.inspect([],1)
    with pytest.raises(ValueError):
        d.inspect([sample(),sample()],2)
    with pytest.raises(ValueError):
        d.decode(dump([sample()]),2)


def sparse():
    rows=[]
    for p in d.EVENING:
        for i,k in enumerate([251,252,252,252,252,253]+[1]*8):
            start=datetime(2015,1,5,18,20)+timedelta(weeks=4*i)
            for ticker in d.SYMBOLS:
                rows.append(sample(start,ticker,p,k))
    return rows


def test_old_pattern():
    stats=audit(sparse())
    assert stats["total"]["over6"]==1326 and d.positive(stats)=="STOP"
    stats["distinct_late"]=101
    with pytest.raises(ValueError):
        d.positive(stats)


def package(role,kind,n=1,author=None):
    info=dict(role=role,kind=kind,inputs="d"*64,files={k:dict(rows=k=="ranks" and 2*n or n,sha=s.sha(k.encode()))
                 for k in ("holds","ranks","rights","charges","panels","support")})
    inv={"review/"+k+".parquet":v["sha"] for k,v in info["files"].items()}
    review=s.sha(s.packed(info))
    inv["review/SUCCESS.json"]=review
    inv.update({str(i):"a"*64 for i in range(606)})
    grant=dict(synthetic=True,role=role,kind=kind)
    if kind=="R":
        grant=dict(synthetic=False,role=role,go="b"*64,approval=s.expected(role,"c"*64,author),
                   proof="check_s607_01.jsonl")
    init=dict(event="START",kind=kind,grant=grant)
    boot=dict(event="BOOT",run="0"*32)
    calls=[dict(event="CALL",start=dict(name=name,status="START",role=role,run_id=boot["run"],
                inputs="d"*64,attempt_id=format(i,"032x"))) for i,name in enumerate(s.IDS)]
    pub=dict(event="PUBLISHED",review=review,bound="d"*64,inventory=inv)
    return [dict(e,role=role) for e in [init,boot,*calls,pub,dict(event="SUCCESS")]],info


@pytest.mark.parametrize("role",s.ROLES)
@pytest.mark.parametrize("change",["ok","run","order","ID","kind","role","go","SHA","cap","counter","extra"])
def test_authority(role,change):
    previous=None if role=="author" else "e"*64
    events,info=package(role,"R",author=previous)
    grant=events[0]["grant"]
    if change=="order":
        events[2],events[3]=events[3],events[2]
    if change=="ID":
        events[3]["start"]["attempt_id"]=events[2]["start"]["attempt_id"]
    if change=="kind":
        events[0]["kind"]="positive"
    if change=="role":
        grant["role"]="pair"
    if change=="go":
        grant["go"]="0"*64
    if change=="SHA":
        events[-2]["review"]="0"*64
    if change=="cap":
        grant["approval"]["limit"]=1
    if change=="counter":
        grant["approval"]["before"]["N"]+=1
    if change=="extra":
        events.append(events[-1])
    raw=b"".join(map(s.packed,events))
    args=(raw,role,"R",s.sha(raw) if change!="run" else "a"*64,"b"*64,"c"*64,previous)
    if change=="ok":
        pub=s.run_info(*args)
        assert s.metadata(s.packed(info),pub,role,"R")== (s.sha(b"holds"),1)
    else:
        with pytest.raises(ValueError):
            s.run_info(*args)


@pytest.mark.parametrize("field",["inputs","role","kind","extra","ranks","charges","holds","missing","size","pin"])
def test_manifest(field):
    events,info=package("author","positive",3094)
    pub=events[-2]
    if field in ("inputs","role","kind"):
        info[field]="wrong"
    if field in ("ranks","charges","holds"):
        info["files"][field]["rows"]-=1
    if field=="extra":
        info["files"]["ghost"]={}
    if field=="missing":
        del info["files"]["holds"]
    if field=="size":
        info["files"]["ranks"]["rows"]=6188.
    if field=="pin":
        info["files"]["holds"]["sha"]="a"*64
    pub["review"]=s.sha(s.packed(info))
    with pytest.raises(ValueError):
        s.metadata(s.packed(info),pub,"author","positive",s.sha(b"holds"))


@pytest.mark.parametrize("mode",["ok","prior","late","bad","closed","missing"])
def test_prior(mode):
    rows=[dict(event="START",scope="author",run="a"*64,code={"f":3},release="c"*64),
          dict(event="SEALED",role="author",run="a"*64,kind="R",rows=1),
          dict(event="COUNTS",total=audit([sample()])["total"]),dict(event="PASS")]
    if mode=="prior":
        rows[0]["release"]="e"*64
    if mode=="late":
        rows[2]["total"]["delayed"]=1
    if mode=="bad":
        rows[1]["run"]="1"*64
    if mode=="closed":
        rows[-1]["event"]="STOP"
    if mode=="missing":
        del rows[-1]
    raw=b"".join(s.packed(dict(x,calls=0)) for x in rows)
    if mode=="ok":
        assert g.prior_pass(raw,{"f":3},"c"*64)=="a"*64
    else:
        with pytest.raises(ValueError):
            g.prior_pass(raw,{"f":3},"c"*64)


@pytest.mark.parametrize("mode",["positive","author","independent"])
def test_no_overwrite(mode,monkeypatch,tmp_path):
    p=tmp_path/"proof"
    monkeypatch.setattr(g,"target",lambda x:p)
    monkeypatch.setattr(g,"code",lambda:{"method":"fake"})
    monkeypatch.setattr(g.shutil,"disk_usage",lambda h:type("Space",(),{"free":2**40})())
    def denied(emit,identity,**params):
        assert s.receipt(p.read_bytes())[0]["scope"]==params["scope"]==mode
        raise ValueError("blocked")
    monkeypatch.setattr(g,"attempt",denied)
    args=[mode]+["a"*64]*{"positive":0,"author":3,"independent":4}[mode]
    with pytest.raises(ValueError,match="blocked"):
        g.run(args)
    raw=p.read_bytes()
    assert [r["event"] for r in s.receipt(raw)]==["START","STOP"]
    with pytest.raises(FileExistsError):
        g.run(args)
    assert p.read_bytes()==raw


def test_artificial_program(monkeypatch):
    docs={}
    rows=sparse()
    body=dump(rows)
    records=[dict(event="START",check=s.PROOF,demo=s.DEMO,columns="review/holds.parquet")]
    for role in s.ROLES:
        events,info=package(role,"positive",3094)
        src=g.TEMP/("S607_test_positive_01_"+role)
        inv=events[-2]["inventory"]
        sub=src/role/"review"
        docs[sub/"holds.parquet"]=body
        info["files"]["holds"]["sha"]=inv["review/holds.parquet"]=s.sha(body)
        docs[sub/"SUCCESS.json"]=s.packed(info)
        events[-2]["review"]=inv["review/SUCCESS.json"]=s.sha(s.packed(info))
        raw=b"".join(map(s.packed,events))
        docs[src/"run.jsonl"]=raw
        records.append(dict(event="TABLE",role=role,run=s.sha(raw),sha=s.sha(body)))
    records.append(dict(event="PASS",total=3094,distinct={"n":102}))
    raw=b"".join(s.packed(dict(v,calls=0)) for v in records)
    docs[g.SOURCE]=raw
    for module in (s,g):
        monkeypatch.setattr(module,"POSITIVE",s.sha(raw))
    seen=set()
    def get(path,pin,limit):
        assert path not in seen and s.sha(docs[path])==pin and len(docs[path])<=limit
        seen.add(path)
        return docs[path]
    monkeypatch.setattr(g,"get",get)
    events=[]
    assert g.attempt(lambda e,**kw:events.append(e),{},"positive")=="CONTROL_OK"
    assert seen==set(docs) and events==["SEALED","COUNTS"]*2


@pytest.mark.parametrize("bad",[[],["R"],["positive","more"],["author","a","b","c"],
                               ["independent","b"*64,"d"*64,"e"*64]])
def test_wrong_scope(bad):
    with pytest.raises(ValueError):
        g.arguments(bad)

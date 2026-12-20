"""One audit of holds in the generated CHECK positive case only."""
from pathlib import Path
import json,os,io
import numpy as np
import pandas as pd
from hashlib import sha256

HERE=Path(__file__).resolve().parent
TEMP=HERE.parents[4]/"data/run/strategy40/S6"
PIN="e2b006e1918fd59b7849fc0f0d2ac3721a8de209b8e3edb17265a7ae664c2421"
DEMO="f82c68bfd33099701081db118da63d9b7a3df22692924376d09ad771d071116e"
PREFIX="S606_test_positive_01"


def read(path,pin):
    assert path.resolve()==path and path.is_file()
    body=path.read_bytes()
    assert sha256(body).hexdigest()==pin
    return body


def records(path,pin):
    return list(map(json.loads,read(path,pin).splitlines()))


def check(f):
    assert list(f)=="path ticker entry stop marked sixth days over6 delayed".split()
    assert len(f.path.unique())==13 and not f.duplicated(["path","ticker","entry"]).any()
    assert set(f.path)=={"REF",*("E_"+p for p in "Q T RH Z AD A BZ B CP CF CU C".split())}
    assert (f.entry.dt.hour.eq(18)&f.entry.dt.minute.ge(20)).all()
    assert f.entry.lt(f.stop).all()
    expected=f.entry.dt.normalize()+pd.offsets.BDay(1)+pd.Timedelta(minutes=610)
    sixth=f.entry.dt.normalize()+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    dates=np.busday_count(f.entry.to_numpy().astype("datetime64[D]")+1,
                          f.stop.to_numpy().astype("datetime64[D]")+1)
    assert (f.marked|f.stop.ge(expected)).all()
    assert f.sixth.eq(sixth).all() and f.days.eq(dates).all() and f.delayed.eq(f.stop.gt(sixth)).all()
    assert f.over6.eq(f.days.gt(6)).all()
    z=f[f.over6]
    assert len(z)==13*102
    distinct=z.drop_duplicates(["ticker","entry","stop","marked"])
    assert len(f)==13*238
    multiplicity=z.groupby(["ticker","entry","stop","marked"]).size().value_counts().to_dict()
    assert not distinct.duplicated(["ticker","entry"]).any()
    def info(part):
        return dict(n=len(part),entries=int(part.entry.nunique()),stocks=int(part.ticker.nunique()),
                    marks=int(part.marked.sum()),days={int(k):int(v) for k,v in part.days.value_counts().items()},
                    starts=dict(part.stop.dt.strftime("%H-%M").value_counts().to_dict()))
    return dict(total=len(f),multiplicity=multiplicity,late=int(f.delayed.sum()),excess=info(z),distinct=info(distinct),
                per_book={k:info(g) for k,g in z.groupby("path")})


def run():
    with (HERE/"positive_holds01.jsonl").open("xb") as file:
        def emit(event,**kw):
            file.write((json.dumps(dict(event=event,calls=0,**kw),sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",check=PIN,demo=DEMO,columns="review/holds.parquet",code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            proof=records(HERE.parent/"morning/check_s606_01.jsonl",PIN)
            assert proof[-2]["kind"]=="positive" and proof[-2]["sha"]==DEMO and proof[-1]["event"]=="PASS"
            packet=records(TEMP/(PREFIX+".jsonl"),DEMO)
            assert packet[0]["history"]==0 and packet[0]["kind"]=="positive" and packet[-1]["event"]=="PASS"
            tables=[]
            for role in ("author","independent"):
                rec,=[e for e in packet if e.get("role")==role and e["event"]=="SEALED"]
                root=TEMP/(PREFIX+"_"+role)
                runs=records(root/"run.jsonl",rec["pin"])
                assert runs[0]["kind"]=="positive" and runs[0]["grant"]["synthetic"] and runs[-1]["event"]=="SUCCESS"
                name="review/holds.parquet"
                pin=runs[-2]["inventory"][name]
                emit("TABLE",role=role,run=rec["pin"],sha=pin)
                tables.append(pd.read_parquet(io.BytesIO(read(root/role/name,pin))))
            pd.testing.assert_frame_equal(*tables,check_exact=True)
            data=check(tables[0])
            assert data==check(tables[1])
            emit("PASS",**data)
            print(data["total"],data["late"],data["excess"],data["distinct"])
        except BaseException as e:
            emit("STOP",error=repr(e)[:280])
            raise


if __name__=="__main__":
    run()

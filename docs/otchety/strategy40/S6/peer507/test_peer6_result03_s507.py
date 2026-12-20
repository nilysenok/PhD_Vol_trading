"""An invented complete release. The reader, schema model and review share one path."""
from copy import deepcopy
import pytest
import model_s507 as model
from test_model_s507 import fake
from test_peer6_review_s507 import fictitious,m
from test_audit_s507 import positive_group
from test_peer6_delivery_s507 import record
from test_peer6_tokens_s507 import margin
from test_peer6_result_s507 import Protected
from codec_s507 import packed,sha,compress
import peer6_result03_s507 as v


def encode(fields,rows):
    n=len(rows)
    step=max(16,(n+498)//499)
    raw=packed(dict(rows=n,columns=fields))+b"".join(
        packed([[r.get(k) for k in fields] for r in rows[i:i+step]]) for i in range(0,n,step))
    blob=compress(raw)
    return blob,dict(sha=sha(blob),bytes=len(blob),plain_sha=sha(raw),plain_bytes=len(raw),rows=n)


def fabricated(mp):
    df=positive_group(fictitious())
    for r in df["stage"]:
        tests=m.cases(df,r["book"],r["part"])
        r.update(underpowered=",".join(t for t,x in tests.items() if x["status"]!="SUPPORTED"))
    df["trades"]=[record(1,True)]
    df["margins"]=[margin(0),margin(1)]
    expected=m.review(df)
    refs,blobs,proof={},{},{}
    header=fake()
    for mode,x in zip(("cash","positive","matrix"),(record(0),record(1,True),record(1))):
        header["columns"][header["index"][mode]["trades"]]=list(x)
    for k,data in df.items():
        fields=list(dict.fromkeys(f for row in data for f in row)) or ["empty"]
        if k!="trades":
            header["columns"][header["index"]["matrix"][k]]=fields
        if k in v.d.tokens.FIELDS:
            mp.setitem(v.d.tokens.FIELDS,k,sha(" ".join(fields).encode()))
            if k=="margins":
                details=dict(defined=1,missing=1,fields=5,scale_bp=10000)
            else:
                for r in data:
                    if r["weight"]:
                        for key in ("sign","fresh","exact"):
                            r[key]=float(r[key])
                n=3*sum(bool(r["weight"]) for r in data)
                details={"NoneType":3*len(data)-n}
                if n:
                    details["Decimal"]=n
            proof[k]=dict(rows=len(data),detail=details)
        blobs[k],refs[k]=encode(fields,data)
    headers=packed(header)
    mp.setattr(model,"HEAD",sha(headers))
    mp.setattr(model,"UNITS",sha(b"units"))
    keys=model.verified_text(headers,b"units")
    return refs,blobs,keys,proof,expected,headers


def test_reproduced(monkeypatch):
    refs,blobs,keys,proof,expected,_=fabricated(monkeypatch)
    assert all(type(names) is tuple for row in keys.values() for names in row.values())
    original=deepcopy(keys)
    with pytest.raises(ValueError,match="layout complete"):
        v.d.decode(refs,blobs,keys,proof)
    result=v.d.decode(refs,blobs,v.adapt(keys),proof)
    assert keys==original and m.review(result)==expected
    assert len(result["exclusions"])==1640 and len(result["ticker_year"])==3094
    assert type(result["support"][-1]["sign"]) is int
    assert sum(x["weight"]>0 for x in result["support"])==1


@pytest.mark.parametrize("table",["complete","support","exclusions","margins"])
@pytest.mark.parametrize("fault",["order","missing","extra","type"])
def test_strict_order(monkeypatch,table,fault):
    refs,blobs,keys,proof,_,_=fabricated(monkeypatch)
    t=keys["matrix"][table]
    keys["matrix"][table]=dict(order=t[::-1],missing=t[:-1],extra=t+("extra",),type=list(t))[fault]
    with pytest.raises(ValueError,match="layout"):
        v.d.decode(refs,blobs,v.adapt(keys),proof)


@pytest.mark.parametrize("error",[None,"reason","pin","sealed","second","gzip","proof","clock"])
def test_from_start(error,monkeypatch):
    mp=monkeypatch
    refs,blobs,_,proof,expected,headers=fabricated(mp)
    fake_code={k:{} for k in ("modules","report","study","witness","publications","analyses")}
    delivery=v.base.delivery
    mp.setitem(delivery.SCOPE,"method",sha(packed(fake_code)))
    mp.setattr(delivery,"TRADES",refs["trades"])
    mp.setattr(delivery,"SIZE",tuple(sum(s[k] for s in refs.values()) for k in ("rows","plain_bytes","bytes")))
    journal=packed(dict(event="START",scope=delivery.SCOPE,utc="t",calls=0,code=fake_code))
    journal+=packed(dict(event="SUCCESS",files=refs,utc="u",calls=0))
    mp.setattr(delivery,"HASH",sha(journal))
    mp.setattr(v.base,"check_blob",lambda *a:journal)
    fakepins={"version":"test"}
    mp.setattr(v.d,"PRIOR",sha(packed(fakepins)))
    mp.setattr(v,"BOUND",sha(packed(fakepins)))
    first=b"synthetic stop"
    mp.setattr(v.d.diag,"STOP",sha(first))
    four={k:refs[k] for k in proof}
    if error=="proof":
        proof["margins"]["rows"]+=1
    diag=packed(dict(event="START",prior=sha(first),calls=0,code=fakepins,manifest=delivery.HASH,scope=v.d.tokens.FIELDS))
    diag+=packed(dict(event="SEALED",files=four,calls=0))
    diag+=b"".join(packed(dict(event="PROVED",table=k,calls=0,**r)) for k,r in proof.items())
    diag+=packed(dict(event="SUCCESS",calls=0))
    mp.setattr(v.d,"DIAG",sha(diag))
    old=packed(dict(event="START",trial="02",calls=0,code=fakepins,manifest=delivery.HASH,
                    prior=sha(first),diagnostic=sha(diag)))
    old+=packed(dict(event="SEALED",calls=0,files=refs if error!="sealed" else {}))
    old+=packed(dict(event="STOP",calls=0,reason="layout complete" if error!="reason" else "unexpected"))
    mp.setattr(v,"STOP",sha(old) if error!="pin" else sha(first))
    store={v.d.RECEIPT:old,v.base.JOURNAL:first,v.d.diag.OUT:diag}
    if error=="second":
        store[v.d.RECEIPT]+=b"\n"
    texts={k:v.files.SRC/k for k in v.files.TEXTS}
    store.update({p:k.encode() for k,p in texts.items()})
    store[texts["headers07/headers01.jsonl"]]=headers
    store[texts["report07/UNITS.md"]]=b"units"
    mp.setattr(v.files,"TEXTS",{k:sha(store[p]) for k,p in texts.items()})
    if error=="gzip":
        blobs["windows"]+=b"extra"
    store.update({v.files.SRC/"report07"/v.base.INPUT/(name+".jsonl.gz"):b for name,b in blobs.items()})
    events=[]
    visited=set()
    def checked(p,n,h):
        assert len(events)==1 and events[0][0]=="START" and p not in visited
        visited.add(p)
        if sha(store[p])!=h or len(store[p])>n:
            raise ValueError("seal")
        return store[p]
    mp.setattr(v.files,"checked",checked)
    mp.setattr(v.files,"log",lambda f,event,**kw:events.append((event,kw)))
    mp.setattr(v.base,"space",lambda:None)
    mp.setattr(v,"code",lambda:{} if events and error=="clock" else fakepins)
    mp.setattr(v,"OUT",Protected())
    if error:
        with pytest.raises(ValueError):
            v.run()
        assert events[-1][0]=="STOP" and not any(k=="SUCCESS" for k,r in events)
    else:
        v.run()
        assert [x for x,q in events]==["START","SEALED","DECODED","SUCCESS"]
        assert visited==set(store) and events[-1][1]["result"]==expected
    with pytest.raises(FileExistsError):
        v.run()

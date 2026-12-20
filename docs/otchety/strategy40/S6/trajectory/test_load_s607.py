"""Small synthetic shape tests. No receipt, matrix, book or maximum inventory opened."""
from fractions import Fraction
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import load_s607 as fg
from profile_s607 import apply


@pytest.mark.parametrize("name",["trace","exact","move_exact"])
@pytest.mark.parametrize("n",[1,2,127,128,129,256,257])
def test_fraction_length(name,n):
    values=fg.stress(name,n,42)
    assert np.array_equal(values,fg.stress(name,n,42))
    for j,x in enumerate(values):
        w=name=="trace"
        assert len(x)==((2223 if w else 964) if j%128==0 else (77 if w else 77+int(j%2==0)))
        num,den=map(int,x.split("/"))
        assert str(Fraction(num,den))==x
        if w:
            assert num>0 and den>0
        else:
            assert den==1<<(1074 if not j%128 else 123)


def test_separate_series():
    assert not np.array_equal(fg.stress("exact",20,94),fg.stress("move_exact",20,97))


@pytest.mark.parametrize("name",["signs","proof","ref_id"])
def test_other_text(name):
    col=fg.stress(name,200,94)
    assert len(col)==200 and all(isinstance(s,str) for s in col)
    if name=="signs":
        assert all(len(s)==8 and set(s)<=set("+-0") for s in col)
    if name=="proof":
        assert all(len(bytes.fromhex(s))==32 for s in col)


@pytest.mark.parametrize("kind",["rights","charges","prefix","events"])
def test_in_memory_only(monkeypatch,kind):
    n=0 if kind=="events" else 129
    monkeypatch.setattr(fg,"limit",lambda *args:n)
    fields={"rights":[("trace","string"),("signs","string"),("M1_first","int64"),("at","timestamp[ns]")],
            "charges":[("proof","string"),("exact","string"),("move_exact","string"),("fees","double")],
            "prefix":[("slot0","int64"),("source_id","string")],"events":[("empty","null")]}[kind]
    schema=[(name,ty,True) for name,ty in fields]
    blob,_,result=fg.serialize(("test","primary",kind),schema)
    tab=pq.ParquetFile(pa.BufferReader(blob))
    assert tab.metadata.num_rows==n
    assert [(f.name,str(f.type),f.nullable) for f in tab.schema_arrow]==schema
    assert set(result)=={name for name,ty in fields}&set(fg.BYTES)
    assert all(x[:2]==(n,2) for x in result.values())


@pytest.mark.parametrize("name",list(fg.BYTES))
@pytest.mark.parametrize("which",["normal","one","count","limit"])
def test_integer_bounds(name,which):
    n=31042*25
    counts={k:(n,fg.LONG[k],fg.BYTES[k]) for k in fg.BYTES}
    if which=="normal":
        assert fg.combine([{},counts])==counts
        return
    counts[name]=dict(one=(n-1,fg.LONG[name],fg.BYTES[name]),count=(n,fg.LONG[name]+1,fg.BYTES[name]),
                      limit=(n,fg.LONG[name],fg.BYTES[name]+1))[which]
    with pytest.raises(ValueError,match="string capacity"):
        fg.combine([counts])


@pytest.mark.parametrize("situation",["right","changed","nonempty","other","wrong","source"])
def test_ref(situation):
    key="REF/primary/orders"
    donor="Q/primary/orders"
    fields={key:[("ticker","null",True)]}
    edit=dict(key=key,name="ticker",sha="one",old="null",kind="string",source="S607/"+donor,source_sha="two")
    current={key:dict(sha="one",rows=0),donor:dict(sha="two",rows=20,fields=[["ticker","string",True]])}
    if situation=="right":
        apply(fields,current,edit)
        assert fields[key]==[("ticker","string",True)]
        return
    if situation=="changed":
        edit["kind"]="int64"
    if situation=="nonempty":
        current[key]["rows"]=1
    if situation=="other":
        edit["source"]="S607/B/primary/orders"
    if situation=="wrong":
        edit["old"]="double"
    if situation=="source":
        edit["source_sha"]="three"
    with pytest.raises(ValueError):
        apply(fields,current,edit)


@pytest.mark.parametrize("t",["events","decisions","orders","ledger","campaigns","prefix","opportunities"])
def test_events(t):
    for p in fg.ARM[2:]:
        assert fg.limit(p,"primary",t)==31042*(1+int(t=="ledger" or
                                      t in ("events","decisions") and p.startswith("E_")))


def test_service_counts():
    assert sum(fg.EXPECTED.values())==238173614
    assert sum(fg.BYTES.values())==204600236
    assert fg.limit("review","","support")==242
    assert fg.limit("review","","charges")==776050
    assert all(fg.limit("CTRL",v,"events")==0 for v in fg.VIEWS[:4])

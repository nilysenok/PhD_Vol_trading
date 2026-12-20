"""Receipt and rendering tests with an entirely fictitious 44-table bundle."""
from copy import deepcopy
import pytest
import peer6_text_s507 as d
import peer6_panels_s507 as views
from test_peer6_review_s507 import fictitious,m
from test_audit_s507 import positive_group
from test_peer6_delivery_s507 import record
from test_peer6_tokens_s507 import margin


@pytest.fixture(scope="module")
def result():
    data=positive_group(fictitious())
    for r in data["stage"]:
        cases=m.cases(data,r["book"],r["part"])
        r.update(underpowered=",".join(t for t,x in cases.items() if x["status"]!="SUPPORTED"))
    data["trades"]=[record(1,True)]
    data["margins"]=[margin(0),margin(1)]
    return m.review(data)


def test_empty(result):
    tables,facts=views.make(result)
    assert len(tables)==9 and facts["counts"]["support"]["SUPPORTED"]==1
    assert facts["duplicates"]==39 and facts["conflicts"]==0 and facts["all_tested"]==80
    assert "A_J" in tables["outcomes"] and "—" in tables["sizes"]


@pytest.mark.parametrize("scale,x,y",[(1,None,"—"),(100,0.,"0"),(10000,-.00075,"−7,5000"),(100,.0075,"+0,7500")])
def test_units(scale,x,y):
    assert views.show(x,scale)==y


@pytest.mark.parametrize("k,i",[("sizes",3),("sizes",7),("comparisons",4),("comparisons",10),
                                ("evening",6),("evening",11),("evening",12),("masks",3),("masks",4)])
def test_bad_value(result,k,i):
    data=deepcopy(result)
    x=data[k][0]
    x[i]=(x[i] or 0.)+1
    if k=="comparisons" and i==10:
        x[9]=1.
    with pytest.raises(ValueError):
        views.make(data)


@pytest.mark.parametrize("error",[None,"extra","number","sha","columns","code"])
def test_verify(monkeypatch,result,error):
    bundle=deepcopy(result)
    code={str(i):str(i) for i in range(38)}
    header=dict(event="START",trial="03",N=21082,code=code)
    monkeypatch.setattr(d,"METHOD",d.sha(d.packed(code)))
    rows={str(i):1 for i in range(44)}
    rows["0"]=46276-43
    sealed=dict(event="SEALED",files={k:dict(rows=v) for k,v in rows.items()})
    decoded=dict(event="DECODED",rows=rows,proofs={})
    end=dict(event="SUCCESS",result=bundle)
    seq=b"".join(d.packed(dict(x,calls=0)) for x in (header,sealed,decoded,end))
    monkeypatch.setattr(d,"ORIGINAL",d.sha(seq))
    values=d.analyze(seq)
    code={"a":"b"}
    raw=d.packed(dict(event="START",code=code,source=d.ORIGINAL,commit=d.COMMIT,calls=0))
    raw+=d.packed(dict(event="SUCCESS",calls=0,**values))
    pin=d.sha(raw)
    doc="\n\n".join(values["panels"].values())+"\n"+pin+"\n"+d.ORIGINAL
    if error=="extra":
        doc+="\n| extraneous |"
    elif error=="number":
        doc=doc.replace("A_J", "A_N")
    elif error=="columns":
        doc=doc.replace("Входы","Покупки")
    elif error=="sha":
        pin="0"*64
    elif error=="code":
        code["a"]="c"
    if error:
        with pytest.raises(ValueError):
            d.verify(raw,pin,doc,code)
    else:
        d.verify(raw,pin,doc,code)

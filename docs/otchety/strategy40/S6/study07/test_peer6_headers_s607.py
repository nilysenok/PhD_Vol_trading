"""Ensure the headers document contains no outcome, size or other payload."""
import pytest
import peer6_headers_s607 as h


def imaginary():
    return [dict(event="START",calls=0),*(dict(event="CONFIRMED",label=label,files=51,
            hidden="unpublished",headers={x:["i",x+"_b"] for x in h.ALL}) for label in h.LABELS),
            dict(event="PASS",calls=0)]


def test_variants():
    r=imaginary()
    r[1]["headers"]["hours"]=[]
    text=h.render(r,"1"*64).decode()
    assert "unpublished" not in text and text.count("| hours |")==2 and "∅" in text
    assert text.count("| ticker_year |")==1
    assert "cash_01, oracle_01, matrix_01 | i ticker_year_b" in text


@pytest.mark.parametrize("bad",[[],None,"name",["a","a"],["a b"],["\n"],[1],["x|x"],[""]])
def test_bad_column(bad):
    r=imaginary()
    r[2]["headers"]["days"]=bad
    with pytest.raises(ValueError):
        h.render(r,"3"*64)


@pytest.mark.parametrize("defect",["start","end","order","extra","missing","pin"])
def test_envelope(defect):
    r=imaginary()
    if defect=="start":
        r[0]["calls"]=1
    if defect=="end":
        r[-1]["event"]="STOP"
    if defect=="order":
        r[2],r[3]=r[3],r[2]
    if defect=="extra":
        r[2]["headers"]["other"]=["a"]
    if defect=="missing":
        r[2]["headers"].pop("days")
    with pytest.raises(ValueError):
        h.render(r,"" if defect=="pin" else "0"*64)

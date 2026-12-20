"""Invented calendar. No reading from the project or any publication."""
import pytest
import peer6_matrix02_s507 as m
from test_audit_s507 import empty,NAMES


def imagined():
    data=empty()
    for r in data["ticker_year"]:
        r["year"]=str(r["year"])
    data["units"]=[dict(ticker=k) for k in sorted(NAMES)]
    return data


def test_roundtrip():
    frame=imagined()
    copy=m.adapt(frame)
    assert m.prev.verify(copy)["exchanges"]==246
    assert all(type(r["year"]) is str for r in frame["ticker_year"])
    assert [dict(r,year=str(r["year"])) for r in copy["ticker_year"]]==frame["ticker_year"]
    for k in frame:
        if k!="ticker_year":
            assert copy[k] is frame[k]


@pytest.mark.parametrize("year",[2015,2015.,True,None,"2014","2022","2015.0"," 2015","02015","２０１５","",[],{}])
def test_bad_year(year):
    data=imagined()
    data["ticker_year"][0]["year"]=year
    with pytest.raises(ValueError):
        m.adapt(data)


@pytest.mark.parametrize("field,value",[("t","bad"),("book","other"),("year","2016")])
def test_bad_key(field,value):
    data=imagined()
    data["ticker_year"][0][field]=value
    with pytest.raises(ValueError):
        m.adapt(data)


@pytest.mark.parametrize("table",["units","ticker_year"])
@pytest.mark.parametrize("defect",["drop","add","repeat"])
def test_keys(table,defect):
    data=imagined()
    rows=data[table]
    if defect=="drop":
        rows.pop()
    elif defect=="add":
        rows.append(rows[0])
    else:
        rows[0]=rows[1]
    with pytest.raises(ValueError):
        m.adapt(data)


def test_later_signals_unchanged():
    data=imagined()
    data["ticker_year"][0]["net"]=.001
    with pytest.raises(ValueError,match="by ticker"):
        m.prev.verify(m.adapt(data))

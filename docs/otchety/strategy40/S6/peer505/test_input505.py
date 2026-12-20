"""Access envelope and synthetic gate cases only, no source files of S5."""
from unittest.mock import patch
import json
import pandas as pd
import pytest
import published505 as r


def message():
    scope=dict(mode="R",round="S505",trial="01",N=r.N,count=r.COUNT,calls=0,decision="GO")
    return {"scope":scope},{"graph":"AGREE","files":dict.fromkeys(r.KEYS),"used":8,"coordinates":0,"edge_changes":0}


def encode(pair):
    return b"\n".join(json.dumps(q).encode() for q in pair)


def test_pinned_trial():
    pins,layout=r.setup()
    assert len(pins["pins"])==5 and len(layout)==35


def test_envelope():
    raw=encode(message())
    r.receipt(raw,r.digest(raw))
    with pytest.raises(ValueError):
        r.receipt(raw+b"\n",r.digest(raw))


@pytest.mark.parametrize("key,value",[("mode","matrix"),("N",20720),("count","0"*64),("trial","02"),
                                     ("calls",1),("calls",False),("N",20888.),("round","S503"),("decision","NO")])
def test_bad_header(key,value):
    pair=message()
    pair[0]["scope"][key]=value
    raw=encode(pair)
    with pytest.raises(ValueError):
        r.receipt(raw,r.digest(raw))


@pytest.mark.parametrize("key,value",[("graph","FRONT_DISAGREEMENT"),("used",2**30),("used",-1),("files",{}),("coordinates",4),("edge_changes",2)])
def test_bad_tail(key,value):
    pair=message()
    pair[1][key]=value
    raw=encode(pair)
    with pytest.raises(ValueError):
        r.receipt(raw,r.digest(raw))


@pytest.mark.parametrize("commit,key",[("HEAD","scores"),("a"*40,"context"),("a"*40,""),
                                      ("a"*40,"../scores"),("a"*40,"positions")])
def test_paths(commit,key):
    with patch.object(r.subprocess,"check_output") as fetch,pytest.raises(ValueError):
        r.blob(commit,key)


def controls():
    prices=[]
    pairs=[]
    stage=[]
    support=[]
    states=[]
    for part in r.PARTS:
        for center in "ABC":
            for prefix in ("","E_"):
                k=prefix+center
                prices.append(dict(book=k,part=part,net=.1,x=.01))
                for b in [prefix+c for c in r.FAMILIES[center]]+(["E_REF"] if prefix else []):
                    pairs.append(dict(a=k,b=b,part=part,net=.01,xs=.01,clean=.02,gross=.02,fee=.01,rf=0.,k=0.))
                count=len(r.REQUIRED[center])
                stage.append(dict(book=k,part=part,required="POSITIVE",day=True,retry="POSITIVE",
                                  eligible=count,sufficient=count,failed="",money=True))
                for check in r.REQUIRED[center]:
                    support.append(dict(book=prefix+check,part=part,sign=1,agreement=True,status="SUPPORTED"))
                for side in "XY":
                    states.append(dict(book=k,part=part,state=side,dates=20,stocks=6,n=60,net=.01,
                                       unit=2,hurdle=10,supported=True))
    return dict(clock=pd.DataFrame(prices),stage=pd.DataFrame(stage),differences=pd.DataFrame(pairs),
                support=pd.DataFrame(support),states=pd.DataFrame(states))


def test_conditions():
    tables=controls()
    assert len(r.book_tests(tables))==12
    z=tables["states"]
    z.loc[z.book.eq("A")&z.state.eq("Y"),"net"]=0
    assert len(r.book_tests(tables))==12
    z.loc[z.book.eq("B")&z.state.eq("Y"),"net"]=0
    with pytest.raises(ValueError):
        r.book_tests(tables)

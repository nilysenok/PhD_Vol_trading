"""Access envelope and synthetic gate cases only, no source files of S5."""
from unittest.mock import patch
import json
import pandas as pd
import pytest
import published504 as r


def message():
    scope=dict(mode="R",round="S504",trial="01",N=r.N,count=r.COUNT,calls=0,decision="GO")
    return {"scope":scope},{"graph":"AGREE","files":dict.fromkeys(r.KEYS),"used":8}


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
                                     ("calls",1),("calls",False),("N",20796.),("round","S503"),("decision","NO")])
def test_bad_header(key,value):
    pair=message()
    pair[0]["scope"][key]=value
    raw=encode(pair)
    with pytest.raises(ValueError):
        r.receipt(raw,r.digest(raw))


@pytest.mark.parametrize("key,value",[("graph","FRONT_DISAGREEMENT"),("used",2**30),("used",-1),("files",{})])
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
    fetch.assert_not_called()


def synthetic():
    cash=[dict(book=p+a,part=d,net=1.,x=1.) for p in r.PREFIXES for a in "ABC" for d in r.PARTS]
    tests=[]
    effects=[]
    stages=[]
    for p in r.PREFIXES:
        for d in r.PARTS:
            for a,q in r.FAMILIES.items():
                for label in {"A":["A"],"B":["B","B_acc","B_N"],"C":["C","C_L","C_H"]}[a]:
                    tests.append(dict(book=p+label,part=d,status="SUPPORTED",sign=1,agreement=True))
                for b in [p+n for n in (*q,"T","Q")]+(["E_REF"] if p else []):
                    effects.append(dict(a=p+a,b=b,part=d,net=1.,xs=1.,k=0.,clean=1.,gross=1.,fee=0.,rf=0.))
                stages.append(dict(book=p+a,part=d,money=True,day=True,required="POSITIVE",evening=True if p else None))
    return {k:pd.DataFrame(v) for k,v in zip(("clock","support","differences","stage"),
                                           (cash,tests,effects,stages))}


def test_gates():
    z=synthetic()
    assert len(r.book_tests(z))==12
    z["differences"].loc[0,"k"]=-1e-20
    with pytest.raises(ValueError):
        r.book_tests(z)


@pytest.mark.parametrize("k,v",[("status","INSUFFICIENT"),("sign",0)])
def test_bad_support(k,v):
    x=synthetic()
    x["support"].loc[0,k]=v
    with pytest.raises(ValueError):
        r.book_tests(x)

@pytest.mark.parametrize("negative,missing,unstable,state",[
    (False,False,False,"POSITIVE"),(False,False,True,"UNSTABLE"),
    (False,True,True,"INSUFFICIENT"),(True,True,True,"REJECT")])
def test_precedence(negative,missing,unstable,state):
    x=synthetic()
    x["support"].loc[1,"agreement"]=not unstable
    if negative:
        x["support"].loc[2,"sign"]=-1
    if missing:
        x["support"].loc[3,"status"]="INSUFFICIENT"
    x["stage"].loc[1,"required"]=state
    assert r.book_tests(x)["B_R1"]["support"]==state


def test_money():
    x=synthetic()
    diff=x["differences"]
    diff.loc[(diff.b=="E_REF")&(diff.a=="E_A"),"clean"]=0
    x["stage"].loc[x["stage"].book=="E_A","money"]=False
    assert r.book_tests(x)["E_A_R2"]["failed"]==["E_REF"]

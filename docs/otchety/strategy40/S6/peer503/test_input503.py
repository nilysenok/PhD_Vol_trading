"""Verify input restrictions without fetching a Git object."""
from unittest.mock import patch
import json
import pytest
import published503 as r


def message():
    scope=dict(mode="R",round="S503",trial="01",N=r.N,count="c"*64,calls=0,decision="GO")
    return {"scope":scope},{"graph":"AGREE","files":dict.fromkeys(r.NAMES),"used":8}


def encode(pair):
    return b"\n".join(json.dumps(q).encode() for q in pair)


def test_pinned_trial():
    assert len(r.setup())==6


def test_envelope():
    raw=encode(message())
    r.receipt(raw,r.digest(raw),"c"*64)
    with pytest.raises(ValueError):
        r.receipt(raw+b"\n",r.digest(raw),"c"*64)


@pytest.mark.parametrize("key,value",[("mode","positive"),("N",20720),("count","0"*64),("trial","02"),
                                     ("calls",1),("round","S502"),("decision","NO")])
def test_bad_header(key,value):
    pair=message()
    pair[0]["scope"][key]=value
    raw=encode(pair)
    with pytest.raises(ValueError):
        r.receipt(raw,r.digest(raw),"c"*64)


@pytest.mark.parametrize("key,value",[("graph","FRONT_DISAGREEMENT"),("used",16*1024**2),("files",{})])
def test_bad_tail(key,value):
    pair=message()
    pair[1][key]=value
    raw=encode(pair)
    with pytest.raises(ValueError):
        r.receipt(raw,r.digest(raw),"c"*64)


@pytest.mark.parametrize("commit,key",[("HEAD","scores"),("a"*40,"context"),("a"*40,""),
                                      ("a"*40,"../scores"),("a"*40,"positions")])
def test_paths(commit,key):
    with patch.object(r.subprocess,"check_output") as fetch,pytest.raises(ValueError):
        r.read(commit,key)
    fetch.assert_not_called()

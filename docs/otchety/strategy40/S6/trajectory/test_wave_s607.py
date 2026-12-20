"""Static bindings and tiny invented rows only. Never invoke a trading callback or create a run."""
import pandas as pd
import pytest
import wave_s607 as w
from samples_s607 import block,DAY,DATES
from events_s607 import paper,QUOTES,STEP
from source_s607 import IDS
from fields_s607 import BRANCHES
from compare_s607 import oracle,ARM
from test_signals_s607 import ROLES
from math import log


def test_pins():
    p=w.pins()
    assert len(p)==54 and len(w.DOCUMENTS)==7 and len(w.sha(w.packed(p)))==64
    assert len(IDS)==len(set(IDS))==26 and all(k.startswith("S6-07:") for k in IDS)
    assert w.LIMIT==256*2**20 and w.RESERVE==3*2**30
    assert tuple(w.ROLES)==ROLES and tuple(w.MODES)==("cash","oracle","matrix")


@pytest.mark.parametrize("role",ROLES)
@pytest.mark.parametrize("kind",["oracle","cash","matrix"])
def test_templates(role,kind):
    dt=DATES[0] if kind=="matrix" else DAY
    n=0
    for i in range(17):
        b=pd.DataFrame(block(dt,i,kind),columns=["vremya",*QUOTES])
        row,_=next(paper("AFLT",b,pd.DatetimeIndex([dt]),role))
        if row["Q"]:
            n+=1
            assert b.open.iat[16]==112 and b.vremya.iat[16]==dt+76*STEP
            assert dt+106*STEP not in set(b.vremya)
            if kind=="oracle":
                assert i==0 and b.open.iat[44]==112.28 and all(row[x] for x in BRANCHES)
                assert row["cell"]==3 and row["trace"]=="100/1"
    assert n=={"cash":0,"oracle":1,"matrix":17}[kind]


def test_oracle_in_memory():
    f=pd.DataFrame([dict(state="READY",den=DAY,A=True,B=True,C=True,cell=3,trace="100/1")])
    t=pd.DataFrame([dict(ticker="AFLT",vhod=DAY+76*STEP,vyhod=DAY+104*STEP,
                         cena_vhoda=112.,cena_vyhoda=112.28,rezultat=log(112.28/112.)-.001)])
    books={p:{"primary":{"tables":{"trades":t.iloc[:0] if p=="REF" else t.copy(),"opportunities":f}}}
           for p in ARM[1:]}
    oracle(books)
    books["E_C"]["primary"]["tables"]["trades"].loc[0,"cena_vhoda"]=111.
    with pytest.raises(ValueError):
        oracle(books)

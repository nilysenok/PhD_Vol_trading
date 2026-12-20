"""Rendering guards on invented numbers."""
from decimal import Decimal
import pytest
from print_review import number, table, verify, earnings


@pytest.mark.parametrize("value,text", [("-0.00001","0,0000"),("0.00155","0,0016"),("-5.23456","−5,2346")])
def test_sign(value,text):
    assert number(Decimal(value))==text


def test_delta():
    fields = ("gross","fee","net","rf","xs")
    assert earnings(dict(zip(fields,"73521")),dict(zip(fields,"35460")))==[4,2,1,4,1]


def test_empty():
    assert number(None)=="—" and number(0)=="0"


@pytest.mark.parametrize("edit", ["cell","tag","table","untagged"])
def test_negative(edit):
    t = table("Test Case",[[1,2]])
    text = "<!-- joint -->\n"+t+"\n"
    assert verify(text,dict(joint=t))==(1,1)
    broken = dict(cell=text.replace("2","0"),tag=text.replace("joint","wrong"),table=text+text,
                  untagged=text+t+"\n")[edit]
    with pytest.raises((KeyError,ValueError)):
        verify(broken,dict(joint=t))

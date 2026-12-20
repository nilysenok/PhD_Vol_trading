"""Hand examples only. No signed fixtures or trading data."""
import pytest
from matched_keys import keys,ORDER


def fake():
    d=dict(matched=[],orientation=[],sensitivity=[])
    for i,(a,b,part) in enumerate(ORDER):
        y=dict(a=a,b=b,part=part)
        value=str(i-1)
        sign=str(int(i>1)-int(i<1))
        d["sensitivity"].append(dict(**y,skip="all",left_buys="2",right_buys="1",
                                     original_sign=sign,original=value,weight="1"))
        d["matched"].append(dict(a=a,b=value,part=part,D=value,weight="1",m1=value,m2="0",
                                  gi="2",gn="-3",dv="2",fee="1",net=value))
        for side in ("left","right"):
            for stage in ("before","kept","lost","weighted"):
                for orientation in ("all","plus","minus","other"):
                    d["orientation"].append(dict(**y,side=side,stage=stage,orientation=orientation,
                                    bp=value if side=="left" else "0",mass="1",buys="2" if side=="left" else "1"))
    return d


def test_key_table():
    d=fake()
    rows=keys(d)
    assert [(r["a"],r["control"],r["part"]) for r in rows]==list(ORDER)
    assert [r["b"] for r in rows]==[str(i-1) for i in range(14)]
    assert not any("control" in r for r in d["matched"])


@pytest.mark.parametrize("table,col,value",[
    ("matched","weight","0"),("matched","a","B"),("matched","part","R2"),("matched","control","AJ"),
    ("matched","D","0"),("matched","b","0"),("matched","net","-0.1"),("matched","m1","0"),
    ("sensitivity","b","AF"),("sensitivity","original_sign","1"),("sensitivity","left_buys","1"),
    ("orientation","b","AF"),("orientation","part","R2"),("orientation","a","B")])
def test_bad_value(table,col,value):
    d=fake()
    d[table][0][col]=value
    with pytest.raises(ValueError):
        keys(d)


@pytest.mark.parametrize("name",["matched","orientation","sensitivity"])
@pytest.mark.parametrize("j",[1,2,12])
def test_swapped(name,j):
    d=fake()
    if name=="orientation":
        j*=32
    d[name][0],d[name][j]=d[name][j],d[name][0]
    with pytest.raises(ValueError):
        keys(d)


def test_empty():
    d=fake()
    for i,item in enumerate(d["matched"]):
        item.update(weight="0",b="",D="",m1="",m2="")
        d["sensitivity"][i].update(weight="0",original_sign="",original="",left_buys="0",right_buys="0")
    for item in d["orientation"]:
        item.update(mass="0",buys="0",bp="")
    assert len(keys(d))==14
    d["matched"][0]["D"]="0"
    with pytest.raises(ValueError):
        keys(d)

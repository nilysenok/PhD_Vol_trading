"""Small in-process fixtures for signatures, support and precision. No saved books."""
from fractions import Fraction as Q
import numpy as np
import pandas as pd
import pytest
import measure_s605 as m
from balance_s605 import accumulated,payments,combine,campaigns
from duration_s605 import calendar
from matched_s605 import author,MATCHES
from check_matched_s605 import evaluate,assemble
from source_s605 import QUOTES
from fields_s605 import WINDOWS
from process_s605 import describe,signals
from trace_s605 import verify as proof
from axes_s605 import changes
from screen_s605 import family,SYMBOLS,YEARS
from overlap_s605 import pair_table

BOTH=["author","independent"]


@pytest.mark.parametrize("role",BOTH)
@pytest.mark.parametrize("t",[2**-65,0.,-2**-65])
def test_subtract(role,t):
    fresh,exact=accumulated(np.array([1.,t,-1.]),role)
    assert fresh==0. and exact==Q(t)
    a=pd.Timestamp("2015-03-02")
    b=a+pd.Timedelta(days=1)
    cells={("AFLT",1):[(a,0,(Q(0),Q(fresh),exact)),(b,1,(Q(0),Q(),Q()))]}
    item=evaluate(role,cells,"all",author([("AFLT",a,1,0,0.),("AFLT",b,1,1,0.)]))
    assert item["stable"]==(t==0)
    assert item["exact_sign"]==int(t>0)-int(t<0)
    omitted=evaluate(role,cells,"AFLT",author([]))
    assert all(omitted[k] is None for k in ("original","exact_sign","stable","prefix","within"))
    broken=author([])
    broken["sign"]=0
    with pytest.raises(Exception):
        evaluate(role,cells,"AFLT",broken)


@pytest.mark.parametrize("role",BOTH)
def test_empty(role):
    frame=combine([pd.DataFrame(columns=["path","ticker","entry","part"])])
    x=pd.DataFrame(dict(den=pd.Series([],dtype="datetime64[ns]"),fill_CF=pd.Series([],dtype=bool)))
    assert not assemble(role,"C","CF","R1",frame,x)


@pytest.mark.parametrize("role",BOTH)
@pytest.mark.parametrize("cut",[True,False])
@pytest.mark.parametrize("sold",[True,False])
def test_carry(role,cut,sold):
    times=pd.to_datetime(["2018-12-28 18:20","2019-01-03 10:10" if cut else "2018-12-31 10:10"])
    table=pd.DataFrame(dict(vremya=times,position=[1.,float(not sold)],open=[10.,10.],
                            close=[10.,10.],div=[0.,0.],ticker="SBER"))
    value=-.001 if sold else -.0005
    book=dict(positions=table,trades=pd.DataFrame([dict(ticker="SBER",vhod=times[0],
              vyhod=times[1] if sold else pd.NaT,rezultat=value)]))
    rows=[dict(ticker="SBER",vhod=times[0],value=value,carry=0.,part="R",
               day=times[1].normalize(),mark=not sold)]
    rows.append(dict(rows[0],part="R1",value=-.0005 if cut else value,carry=-.0005 if cut and sold else 0.,
                     mark=cut or not sold,day=times[int(not cut)].normalize()))
    rank=pd.DataFrame(rows)
    facts=calendar({"A":book},role)
    checked=campaigns("A",book,rank,role,facts)
    assert len(checked)==1 and checked.iloc[0].original==checked.iloc[0].fresh
    rank.loc[1,"carry"]=.01
    with pytest.raises(Exception):
        campaigns("A",book,rank,role,facts)


def test_late_pair():
    f=pd.DataFrame([dict(i=k,entry="2018-10-10T12:30:00",exit="2018-10-10T12:40:00")
                    for k in (0,15,17)])
    rows=pd.DataFrame([dict(i=i,t="SBER",d="2018-10-10",exp=1.,gn=0.,gi=0.,b=0.,
                            dv=0.,fee=.001,net=-.001,xs=-.001) for i in range(18)])
    l,r=[pair_table(role,rows,f) for role in BOTH]
    assert set(zip(l[0].i,l[0].j))=={(0,15),(0,17),(15,17)}
    pd.testing.assert_frame_equal(l[0],r[0])
    pd.testing.assert_frame_equal(l[1],r[1])


@pytest.mark.parametrize("role",BOTH)
def test_inert(role):
    index=pd.MultiIndex.from_product([pd.to_datetime([str(y)+"-05-01" for y in YEARS]),SYMBOLS],
                                      names=["den","ticker"])
    z=index.to_frame(index=False).assign(X=0.,K=0.,net=0.)
    om,grid=changes(family(dict.fromkeys(m.PATHS,z),role),None)
    assert len(om)==1824 and len(grid)==10944 and grid.corrected.isna().all()


@pytest.mark.parametrize("role",BOTH)
@pytest.mark.parametrize("k",[0,7,10,13,16])
def test_features(role,k):
    from examples_s605 import pattern
    from source_s605 import paper
    from trace_s605 import defects
    date=pd.Timestamp("2017-12-04")
    z=pd.DataFrame(pattern(k),columns=QUOTES)
    z["vremya"]=pd.date_range(date+pd.Timedelta(hours=10),periods=47,freq="10min")
    (r,t),=list(paper("SBER",z,pd.DatetimeIndex([date]),role))
    f=pd.DataFrame([r]).assign(ticker="SBER",part="R1",REF=True,fill_REF=True)
    tape=pd.DataFrame([t],columns=["source_id","slots","defects","trace"])
    proof(f,tape,z.assign(ticker="SBER"),role)
    assert len(defects(f,tape))==len(WINDOWS)
    f.loc[0,"C46"]=1000.
    with pytest.raises(Exception):
        proof(f,tape,z.assign(ticker="SBER"),role)

"""Zero-I/O examples and deliberate mutations. No historic or generated books."""
from fractions import Fraction as Q
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import measure_s606 as m
from balance_s606 import accumulated,combine,campaigns
from duration_s606 import calendar
from matched_s606 import summary
from check_matched_s606 import audit
from trace_s606 import increments
from axes_s606 import changes
from screen_s606 import family,YEARS
from screen01 import SYMBOLS
from overlap_s606 import pair_table,named
from finance_s606 import deposits,portfolios,rates
from binary_s606 import solve
from process_s606 import condition
from fixture_s606 import pattern,ZONE

BOTH=["author","independent"]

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
                            dv=0.,fee=.001,net=-.001,xs=-.001) for i in range(25)])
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
    assert len(om)==2976 and len(grid)==17856 and grid.corrected.isna().all()



@pytest.mark.parametrize("role",BOTH)
@pytest.mark.parametrize("t",[2**-65,0.,-2**-65])
def test_subtract(role,t):
    fresh,exact=accumulated(np.array([1.,t,-1.]),role)
    assert fresh==0. and exact==Q(t)
    a=pd.Timestamp("2015-03-02")
    b=pd.Timestamp("2017-03-03")
    rows=[("AFLT",a,1,0,0.,fresh,exact,[]),("AFLT",b,1,1,0.,0.,Q(),[])]
    years=[2015,2016,2017,2018]
    tests={i:summary([r for r in rows if r[0]!=i and str(r[1].year)!=i],role,i=="all")
           for i in ["all",*SYMBOLS,*map(str,years)]}
    out=audit(rows,tests,years,role)
    assert len(out)==22 and out[0]["stable"]==(t==0)
    assert out[0]["exact_sign"]==int(t>0)-int(t<0)
    assert out[1]["weight"]==0 and out[1]["stable"] is None
    tests["all"]["exact"]["num"]="100"
    with pytest.raises(Exception):
        audit(rows,tests,years,role)


@pytest.mark.parametrize("case",range(1,18))
@pytest.mark.parametrize("ninth",[None,99.])
def test_pretrade(case,ninth):
    v=np.array(pattern(case))
    data=solve(list(ZONE),v,100.5)
    r=SimpleNamespace(**data,source_id="key",old=100.,prebar=-1)
    item=increments(r,v,100.,ninth)
    assert item["available"] and item["slot9"]==(ninth is not None)
    if r.C and r.g==r.u:
        assert item["g_u"] is None
    for p in m.PATHS[1:]:
        f=pd.DataFrame([data])
        assert all(g.iat[0] for _,g in condition(f,p))==data[p.removeprefix("E_")]
    r.trace="0/1"
    with pytest.raises(Exception):
        increments(r,v,100.,ninth)


@pytest.mark.parametrize("count",[1,16,17])
@pytest.mark.parametrize("status",["div","pending","expired"])
def test_reserve(count,status):
    d=pd.Timestamp("2017-06-02")
    entered=pd.DataFrame(columns=["path","exit","net"])
    f=pd.DataFrame([dict(path="A",den=d,selected=True,decision=d+pd.Timedelta(minutes=690),
                         opening=d+pd.Timedelta(minutes=700),session="DAY",own=status)]*count)
    z=deposits(f,entered)
    a=z[(z.path=="A")&(z.part=="R")].iloc[0]
    assert a.negative==int(count==17) and a.pending==count*int(status=="pending")
    assert a.final==pytest.approx(1.-1.0005*a.pending/17)


@pytest.mark.parametrize("empty",[True,False])
@pytest.mark.parametrize("marked",[True,False])
def test_money_dates(empty,marked):
    at=pd.Timestamp("2018-12-28 11:40")
    end=pd.NaT if marked else pd.Timestamp("2019-01-03 10:00")
    fee=.0005 if marked else .001
    d=pd.DataFrame([dict(i=1,t="AFLT",d=date,gn=0.,gi=0.,b=0.,dv=0.,fee=c,rf=0.,net=-c,xs=-c)
       for date,c in (("2018-12-28",.0005),("2019-01-03",fee-.0005))])
    t=pd.DataFrame([dict(i=1,t="AFLT",entry=at,exit=end,fee=fee,net=-fee,xs=-fee)])
    f=pd.DataFrame([dict(i="AFLT",path="Q",den=at.normalize(),entry=at,exit=end,
                         cap=at.normalize()+pd.Timedelta(minutes=1040),session="DAY",weekdays=4)])
    if empty:
        f=f.iloc[:0]
        t=t.iloc[:0]
        d[["fee","net","xs"]]=0.
    fills,active=portfolios(dict(D=d,T=t,F=f))
    assert len(active)==(0 if empty else 2)
    if not empty:
        assert list(active.part)==["R1","R2"] and rates(fills)["paid"]==fee*10000


def test_ticker_overlap():
    t=pd.DataFrame([dict(t=x,i=i,entry=day+"T"+a,exit=day+"T"+b) for x,i,day,a,b in [
        ("AFLT",0,"2017-10-10","11:40","17:20"),("AFLT",1,"2017-10-10","17:20","18:30"),
        ("AFLT",2,"2017-10-10","15:00","16:00"),("IRAO",3,"2017-10-10","15:00","16:00")]])
    d=pd.DataFrame([dict(i=i,t=x,d="2017-10-10",net=-.01) for i in range(25) for x in ("AFLT","IRAO")])
    l=pd.DataFrame([dict(i=i,j=j,d="2017-10-10") for i,j in [(0,2),(0,3),(2,3)]])
    a,b=[named(role,d,t,l) for role in BOTH]
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    assert len(a)==900 and a.losses.sum()==2 and a.tickers.sum()==2
    assert a.loc[a.losses>0,"j"].eq(2).all()


def examples(case):
    from coverage_s606 import NAMES
    from fields_s606 import FIELDS
    rights=[]
    signals=[]
    gates=[]
    for date in (pd.Timestamp("2016-01-05"),pd.Timestamp("2020-04-02")):
        v=np.asarray(pattern(case))
        attrs=solve(list(ZONE),v,100.5)
        row=dict(**attrs,source_id=str(date),den=date,ticker="AFLT",old=100.,prebar=-1,REF=True,
                 night_REF=True,ask_night_REF=True,free_REF=True)
        for p in NAMES[1:]:
            flag=attrs[p.removeprefix("E_")]
            row[p]=flag
            for key in ["select_","fill_","free_","clean_"]:
                row[key+p]=flag if key=="select_" else key=="free_"
            if p.startswith("E_"):
                row["night_"+p]=row["ask_night_"+p]=not flag
            gates.append(dict(path=p,den=date,session="DAY",exit=pd.NaT,source_id=str(date),
                              own="div" if flag else "none"))
        rights.append(row)
        signals.append(increments(SimpleNamespace(**row),v,100.,100.))
    return pd.DataFrame(rights),pd.DataFrame(signals),pd.DataFrame(gates)


@pytest.mark.parametrize("case",[1,8,15,17])
def test_steps(case):
    from process_s606 import compare_flags,study,displaced
    z,i,f=examples(case)
    x=pd.DataFrame([dict(session="NIGHT",source_id=t.source_id,path=p,part="R1",net=.001)
            for t in z.itertuples() for p in ["REF",*m.PATHS[13:]] if getattr(t,"night_"+p)])
    for field in ("price","gap","wait"):
        x[field]=100.
    report=study(z,i,f,x)
    assert not report["funnel"].empty
    assert len(compare_flags(z,x))
    lost=displaced(z,f,x)
    assert len(lost) and set(lost["case"])<={"common","failed_day"}


@pytest.mark.parametrize("role",BOTH)
def test_addresses(role):
    from events_s606 import QUOTES,paper,WEEKDAYS,PREFIX
    from trace_s606 import verify
    a,b=WEEKDAYS[:2]
    frame=pd.DataFrame([*(tuple([c]*4+[1]) for c in ZONE),*pattern(8)],columns=QUOTES)
    frame["ticker"]="AFLT"
    frame["vremya"]=[*pd.date_range(a+pd.Timedelta("16h50min"),periods=6,freq="10min"),
                     *pd.date_range(b+pd.Timedelta("10h"),periods=9,freq="10min")]
    clock=pd.DatetimeIndex([a,b])
    features,prefix=zip(*paper("AFLT",frame,WEEKDAYS,clock,role))
    f=pd.DataFrame(features)
    tape=pd.DataFrame(prefix,columns=PREFIX)
    output=verify(f,tape,frame,role)
    assert output.W8.count()==1 and output.available.sum()==0
    tape.loc[1,"slot1"]=-1
    with pytest.raises(Exception):
        verify(f,tape,frame,role)


def test_select():
    books={}
    for p in m.PATHS:
        prefix="selected/id_"+("S6-06:"+p).encode().hex()+"_test/primary/"
        for field in m.BOOK+["campaigns","prefix","opportunities"]:
            books[prefix+field+".parquet"]="f"*64
    books.update(dict.fromkeys(m.EXTRA,"f"*64))
    selected=m.select(books)
    assert len(selected)==283 and all("opportunities" not in name for name in selected)
    del books["review/charges.parquet"]
    with pytest.raises(Exception):
        m.select(books)


def test_empty_summary():
    from process_s606 import describe
    from fields_s606 import PREFIX
    from coverage_s606 import MATCHES,PARTS
    from matched_s606 import match
    from axes_s606 import changes
    from flows_s606 import COLUMNS,TIMES,VALUES
    from finance_s606 import FIELDS
    from parts01 import RANKS
    z,i,orders=examples(8)
    z=z.assign(own=z.den-pd.Timedelta(days=1),prior=z.den-pd.Timedelta(days=1),
               cause="",gaps=0,zeros=0,previous_slots=6,REF=False,night_REF=False,ask_night_REF=False)
    i=i.assign(prior_incomplete=False,after_old=True)
    for k in m.PATHS[13:]:
        z["night_"+k]=z["ask_night_"+k]=False
    flow=orders.reindex(columns=["path",*COLUMNS]).copy()
    for col in TIMES:
        flow[col]=pd.to_datetime(flow[col])
    for col in VALUES:
        flow[col]=flow[col].astype(float)
    flow["selected"]=False
    flow["prompt"]=False
    flow["weekdays"]=0
    flow["closed_same"]=False
    flow["i"]="AFLT"
    flow["decision"]=flow.den+pd.Timedelta(minutes=690)
    table=pd.DataFrame(columns=["i","t","entry","exit","net","xs","fee"])
    for k in ("fee","net","xs"):
        table[k]=table[k].astype(float)
    d=pd.DataFrame([dict(i=0,t="AFLT",d="2016-01-05",**dict.fromkeys(FIELDS,0.))])
    data=dict(D=d,T=table,F=flow,I=i,W=pd.DataFrame())
    ranks=pd.DataFrame(columns=["path",*RANKS])
    panel=pd.MultiIndex.from_product([pd.to_datetime([str(y)+"-05-01" for y in YEARS]),SYMBOLS],
                                      names=["den","ticker"]).to_frame(index=False).assign(X=0.,K=0.,net=0.)
    abc=family(dict.fromkeys(m.PATHS,panel),"author")
    abc.update(match=match(z,pd.DataFrame(columns=["path","part"]),"author"),earnings={},
               decision=dict(A=dict(stage="INSUFFICIENT",money=dict.fromkeys(range(202),None),
                                    unstable=[],insufficient=[])))
    out=describe(z,None,data,dict(ranks=ranks),abc,None)
    assert len(out)==18 and out["matched"].net.isna().all()
    assert len(out["means"])==144 and out["means"].mass.eq(0.).all()


@pytest.mark.parametrize("role",BOTH)
@pytest.mark.parametrize("skip",[False,True])
def test_flow(role,skip):
    from flows_s606 import flow
    from source_s606 import SCHEMAS
    from events_s606 import STEP,QUOTES
    from fixture_s606 import bar
    d=pd.Timestamp("2017-06-02")
    raw=pd.DataFrame([bar(100)]*54,columns=QUOTES).assign(ticker="AFLT",div=0.,zapret_div=False)
    raw["vremya"]=pd.date_range(d+60*STEP,periods=54,freq=STEP)
    raw["position"]=np.zeros(len(raw))
    s="fiction"
    events=pd.DataFrame([dict(bar=8,ticker="AFLT",source_id=s,session="DAY",signal_date=d,signal_time=d+69*STEP)])
    if skip:
        raw=raw.drop(10).reset_index(drop=True)
    book={k:pd.DataFrame(columns=v) for k,v in SCHEMAS.items()}
    rights=pd.DataFrame([dict(ticker="AFLT",den=d,state="READY",at=d+69*STEP,source_id=s,free_A=True,
                             A=True,select_A=True,fill_A=not skip)])
    book["decisions"].loc[0]=["AFLT",s,8,d+69*STEP,"DAY",True,"selected",False,False,False,False]
    status="expired" if skip else "filled"
    book["orders"].loc[0]=["AFLT",s,8,status,-1 if skip else 10,d+70*STEP,d+71*STEP,status]
    if not skip:
        raw.loc[10:43,"position"]=1.
        due=d+104*STEP
        for j in (10,44):
            book["ledger"].loc[j]=["AFLT",j,raw.vremya[j],int(j==44),int(j==10),1 if j==10 else -1,
                                    .0005,100.,s,"entry" if j==10 else "cap",due]
        book["campaigns"].loc[0]=["AFLT",s,"DAY",10,d+70*STEP,due,-1,pd.NaT,due,44,due,
                                  d+pd.offsets.BDay(6)+60*STEP,0,False,False,d+114*STEP]
    book.update(positions=raw,events=events)
    assert flow("A",book,rights).own.iat[0]==status
    rights.loc[0,"free_A"]=False
    with pytest.raises(Exception):
        flow("A",book,rights)


def test_conditional_and_money():
    from components_s606 import components
    from matched_s606 import match
    from finance_s606 import FIELDS
    f=pd.concat([examples(i)[0] for i in [8,1,7,5]],ignore_index=True)
    tape=pd.DataFrame([r for i in [8,1,7,5] for r in examples(i)[1].to_dict("records")])
    f["den"]=pd.to_datetime([d+pd.Timedelta(days=2*(i//2)) for i,d in enumerate(f.den)])
    f["source_id"]=tape["source_id"]=f.den.astype(str)
    ranks=[]
    daily=[]
    for p in m.PATHS[1:]:
        f["fill_"+p]=f[p]
        for j,r in f[f[p]].iterrows():
            net=.0001*(j-4)
            part="R1" if r.den.year<2019 else "R2"
            ranks.append(dict(ticker=r.ticker,vhod=r.den+pd.Timedelta(minutes=700),part=part,day=r.den,
                              path=p,value=net,entry=r.den+pd.Timedelta(minutes=700),
                              original=net,fresh=net,exact=str(Q(net))))
            daily.append(dict(path=p,part=part,date=r.den,t=r.ticker,session="DAY",
                              net=net,xs=net,rf=0.,fee=.001,b=net+.001,gn=0.,gi=0.,dv=0.))
    ranks=pd.DataFrame(ranks)
    recorded=match(f,ranks,"author")
    assert recorded==match(f,ranks,"independent")
    results=components(f,tape,pd.DataFrame(daily),ranks,dict(match=recorded))
    assert len(results["means"])==144 and results["matched"].net.notna().any()
    assert np.allclose(results["matched"].net,results["matched"].D,equal_nan=True)


def test_tamper_amount():
    from finance_s606 import rates
    d=pd.Timestamp("2020-03-02")
    row=dict(den=d,t="AFLT",gn=0.,gi=0.,b=0.,dv=0.,fee=.001,net=-.001,xs=-.001,rf=0.,
             exit=pd.NaT,weekdays=0)
    with pytest.raises(Exception):
        rates(pd.DataFrame([row]))

"""Fictitious positive, zero and negative money paths. Test modules have no external readers."""
import csv
from io import StringIO
import pytest
import r6_compare_s607 as r
import r6_funding_s607 as f
from decimal import Decimal as D


def strings(**fields):
    return {k:str(v) if v is not None else "" for k,v in fields.items()}


def reserve():
    # Two fills, one closed, another marked. An additional request stays pending.
    orders=[strings(selected=2,filled=2,own="filled",unclosed=1),
            strings(selected=1,filled=0,own="pending",unclosed=0)]
    pos=strings(net=D("0.02")/17,buys=2,closed=1)
    final=1+(D("0.03")-D("2.001"))/17
    row=strings(requests=3,decisions=2,negative=1,lowest=-.01,deficit=.01,part="R",pending=1,
                marked=1,final=final)
    return row,orders,pos,D("-.01"),r.Bounds()


def test_reserve():
    assert f.reserve(*reserve())["unfilled"]==1


@pytest.mark.parametrize("key,value",[("requests",2),("decisions",0),("negative",0),("negative",3),
                                       ("marked",0),("lowest",.01),("final",1),("pending",0),("deficit",0)])
def test_reserve_mutation(key,value):
    args=reserve()
    args[0][key]=str(value)
    with pytest.raises(ValueError):
        f.reserve(*args)


def money():
    return strings(gn=0,gi=0,dv=0,b=D(".01")/17,net=D(".009")/17,rf=D(".001")/17,
                   xs=D(".008")/17,fee=D(".001")/17,buys=1,closed=1,sides=2,
                   unit=100,paid=10,hurdle=20,breakeven=45,
                   stress1=D(".0078")/17,stress5=D(".007")/17)


def test_fee():
    assert f.group(money(),r.Bounds())==(1,1)


@pytest.mark.parametrize("field",list(money()))
def test_fee_mutation(field):
    x=money()
    x[field]=str(D(x[field])+D(".0001"))
    with pytest.raises(ValueError):
        f.group(x,r.Bounds())


def ceiling():
    group=strings(n=20,k=5,fixed=6,b=5,common=11,added=0,lost=15,status="conditional",slot_changed=0,
                  night_changed=0,posting_changed=0,cost_changed=0,upper_net=1,upper_move=1,upper_xs=1,upper_K5=1)
    return (group,strings(net=-1,move=0,xs=0,K5=0,buys=10,h5=1),
            strings(buys=25,h5=1,carry=1),r.Bounds())


def test_ceiling():
    r.bounds(*ceiling())


@pytest.mark.parametrize("key",["n","k","fixed","b","added","cost_changed","slot_changed","night_changed","posting_changed"])
def test_ceiling_wrong(key):
    args=ceiling()
    args[0][key]="1"
    with pytest.raises(ValueError):
        r.bounds(*args)


@pytest.mark.parametrize("key",["move","net","xs","K5"])
def test_ceiling_absent(key):
    args=ceiling()
    args[0].update(status="funding_changed",cost_changed="1")
    for x in ("net","move","xs","K5"):
        args[0]["upper_"+x]=""
    r.bounds(*args)
    args[0]["upper_"+key]="0"
    with pytest.raises(ValueError):
        r.bounds(*args)


def fake(monkeypatch):
    import test_aggregate_s607 as original
    from test_peer6_s607 import fabricated
    prior=original.summary.summarize
    rows={}
    def receive(*args):
        t=prior(*args)
        for k,raw in fabricated(dict(t)).items():
            rows[k]=list(csv.DictReader(StringIO(raw)))
        return t
    monkeypatch.setattr(original.summary,"summarize",receive)
    original.test_no_trades(monkeypatch)
    for k in rows["masks"]:
        k.update(N="333",corrected=k["L"])
    for k in rows["C"]:
        k.update(u="0",rf="0",gross="0",limit="")
    for name in ("execution","time","state"):
        seen=set()
        for row in rows[name]:
            key=(row["part"],row["path"],row["session"])
            row["n"]=str(dict(R1=17731,R2=13311)[row["part"]]) if key not in seen else "0"
            seen.add(key)
    for row in rows["funnel"]:
        if row["stage"]=="all":
            n=dict(R1=17731,R2=13311)[row["part"]]
            starts=previous={"n":n,"dates":n//17,"papers":17}
            row.update({k:str(v) for k,v in starts.items()})
        current={k:int(row[k]) for k in starts}
        for field,value in current.items():
            row["base_"+field]=str(value/starts[field])
            row["share_"+field]=str(value/previous[field]) if previous[field] else ""
        previous=current
    return rows


def test_synthetic(monkeypatch):
    data=fake(monkeypatch)
    result=r.validate(data,333)
    assert result["checks"]>10000 and not result["rounded"]
    for k,v in (("N","332"),("corrected",""),("corrected","0")):
        x=data["masks"][0]
        before=x[k]
        x[k]=v
        with pytest.raises(ValueError):
            r.family(data,333,r.Bounds())
        x[k]=before


def test_exhibits(monkeypatch):
    import r6_report_s607 as show
    data=fake(monkeypatch)
    for x in data["scores"]:
        x.update({k:'0' for k in ("dohodnost_pct","prosadka_pct","dolya_pribylnyh_dnej_pct",
                                  "ekspoziciya_pct","without_best5")})
    rendered=show.exhibits(data).decode()
    assert "Исходные ставки по отдельным датам не проверялись" in rendered
    lines=[x for x in rendered.splitlines() if x.startswith("| ")]
    assert len(lines)==11*2+168 and rendered.count("## ")==11
    for target in data["scores"]:
        if target["p"]=="E_C":
            target["without_best5"]="0.01"
    with pytest.raises(ValueError,match="W5"):
        show.exhibits(data)


@pytest.mark.parametrize("value",["Infinity","-Infinity","NaN"])
def test_no_missing_as_zero(value):
    import r6_report_s607 as show
    with pytest.raises(ValueError):
        show.value(value)
    assert show.value("")==show.value(None)=="—"
    assert show.value("0")=="0" and "E" in show.value("1e-14")
    assert show.pp("-.1")=="−10,0000" and show.bp("0.001")=="10,0000"


@pytest.mark.parametrize("malformed",[[["x|x"]],[["x\ny"]],[["x","y"]],[]])
def test_bad_row(malformed):
    import r6_report_s607 as show
    with pytest.raises(ValueError):
        show.table("k",malformed)


def allocation():
    years=[]
    quarters=[]
    for year in range(2015,2022):
        for ticker in f.TICKERS:
            x=strings(t=ticker,b=".05",gn=0,gi=0,dv=0,u=2,fee=".001",net=".049",rf=".002",xs=".047",
                      buy=1,sell=1,exp=2)
            years.append(dict(x,year=str(year)))
            quarters.append(dict(x,quarter=str(year)+"Q1"))
    return years,quarters


def test_allocation():
    x,y=allocation()
    f.allocation(x,y,r.Bounds())
    y[0].update(rf=".003",xs=".046")
    y[1].update(rf=".001",xs=".048")
    for k in f.MONEY:
        assert f.total(x,k)==f.total(y,k)
    for row in y:
        f.settlement(row,r.Bounds())
    with pytest.raises(ValueError):
        f.allocation(x,y,r.Bounds())


@pytest.mark.parametrize("table,field,mutation",[(1,"quarter","2021Q5"),(0,"t","ABC"),(1,"t","ABC"),
                    (0,"year","2021"),(1,"quarter","2016Q1"),(1,"quarter","2016.0Q1")])
def test_period_renaming(table,field,mutation):
    values=allocation()
    values[table][0][field]=mutation
    with pytest.raises(ValueError):
        f.allocation(*values,r.Bounds())


@pytest.mark.parametrize("k",["u","fee","sell","buy"])
def test_period_fees(k):
    x,y=allocation()
    x[0][k]=y[0][k]="0"
    with pytest.raises(ValueError):
        f.allocation(x,y,r.Bounds())


def price_rows(n,missing):
    from r6_filter_s607 import LEG
    out=[]
    for leg in LEG:
        size=n-missing if leg=="waiting" else n
        value={"waiting":size*D("0.001"),"entry_gap":n*D("-0.002"),
               "entry_C14":-(n+missing)*D("0.001")}.get(leg,D(0))
        out.append(strings(leg=leg,n=size,positive=size*int(value>0),sum=value if size else None))
    return out,[strings(category="no15",n=missing)],n,r.Bounds()


@pytest.mark.parametrize("n,missing",[(0,0),(1,0),(1,1),(3,1),(3,3)])
def test_missing_slot(n,missing):
    from r6_filter_s607 import waiting
    args=price_rows(n,missing)
    waiting(*args)
    r.one(args[0],leg="entry_gap")["sum"]="0.01"
    with pytest.raises(ValueError):
        waiting(*args)


@pytest.mark.parametrize("field,corrupt",[("sum",""),("positive","2"),("leg","unknown"),("n","2")])
def test_bad_event(field,corrupt):
    from r6_filter_s607 import waiting
    args=price_rows(2,1)
    r.one(args[0],leg="waiting")[field]=corrupt
    with pytest.raises(ValueError):
        waiting(*args)


@pytest.mark.parametrize("path",["A","E_A","B","E_B","C","E_C","Q","E_CH"])
def test_funnel_boundaries(path):
    from r6_filter_s607 import phases,funnel
    rows=[strings(stage=k,n=2,dates=1,papers=2,share_n=1,share_dates=1,share_papers=1,
                  base_n=1,base_dates=1,base_papers=1) for k in phases(path)]
    funnel(path,rows,r.Bounds())
    for k in rows[0]:
        with pytest.raises(ValueError):
            funnel(path,rows[:-1]+[dict(rows[-1],**{k:"3"})],r.Bounds())
    with pytest.raises(ValueError):
        funnel(path,rows[::-1],r.Bounds())


def fee_limit():
    # A year with no turnover may have an accrual on the initial position.
    return strings(net=.008,rf=.003,xs=.005,u=2,fee=.001,gross=.009,limit=.003)


def test_fee_limit():
    x=fee_limit()
    f.commission(x,x,r.Bounds())
    x.update(u="0",fee="0",gross=x["net"],limit="")
    f.commission(x,x,r.Bounds())
    x["limit"]="0"
    with pytest.raises(ValueError):
        f.commission(x,x,r.Bounds())


@pytest.mark.parametrize("k",list(fee_limit()))
def test_fee_limit_mutation(k):
    x=fee_limit()
    with pytest.raises(ValueError):
        f.commission(x,dict(x,**{k:"0"}),r.Bounds())


def hurdle_example():
    return strings(paid=D(".001")/17,funding=D(".0004")/17,carried=D(".0005")/17,night=D("-.0003")/17,
                   buys=1,sides=2,target=12,unit=22,balance=D(".001")/17,breakeven=10)


def test_hurdle():
    r.hurdle(hurdle_example(),r.Bounds())
    x=hurdle_example()
    x.update(buys="0",sides="0",funding="0",paid="0",balance=str(D(".0002")/17))
    r.hurdle(x,r.Bounds())


@pytest.mark.parametrize("key",list(hurdle_example()))
def test_hurdle_wrong(key):
    x=hurdle_example()
    x[key]="0"
    with pytest.raises(ValueError):
        r.hurdle(x,r.Bounds())

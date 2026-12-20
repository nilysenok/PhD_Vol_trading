"""Generate all summary shapes from invented values. No files or historical book access."""
import pandas as pd
import pytest
import measure_s607 as m
from screen01 import SYMBOLS
from parts01 import RANKS
from fixture_s607 import pattern
from fields_s607 import PREFIX
from matched_s607 import match
from screen_s607 import family,YEARS
from flows_s607 import COLUMNS,TIMES,VALUES
from finance_s607 import FIELDS
from coverage_s607 import PAIRS,EXTRA
import summary_s607 as summary


@pytest.mark.parametrize("role",["author","independent"])
def test_claim(role):
    import publish_s607 as pub
    record=pub.claim(role,"a"*64)
    assert record["role"]==role and record["calls"]==0 and record["out"].endswith("S607_analysis_"+role+"_01")
    assert len(pub.KEYS)==len(set(pub.KEYS))==16
    assert len(PAIRS)==25 and len(EXTRA)==16


def test_no_trades(monkeypatch):
    import json
    from events_s607 import paper,QUOTES,WEEKDAYS
    from trace_s607 import verify
    actor="author"
    raw=pd.DataFrame(pattern(8),columns=QUOTES).assign(ticker="AFLT")
    raw["vremya"]=pd.date_range(WEEKDAYS[1]+pd.Timedelta("10h"),periods=15,freq="10min")
    keys,prefix=zip(*paper("AFLT",raw,WEEKDAYS,actor))
    z=pd.DataFrame(keys)
    index=verify(z,pd.DataFrame(prefix,columns=PREFIX),raw,actor)
    # Two gaps and one valid decision on a deliberately sparse calendar.
    ix=[0,1,len(z)-1]
    z=z.iloc[ix].reset_index(drop=True)
    index=index.iloc[ix].reset_index(drop=True)
    data=[]
    flags={}
    for p in m.PATHS:
        if p.startswith("E_"):
            flags[p]=z[p[2:]]
        for k in ("free_","select_","fill_","clean_","night_","ask_night_"):
            flags[k+p]=k=="free_"
        if p=="REF":
            flags["REF"]=False
        for r in z.itertuples():
            for session in (["NIGHT"] if p=="REF" else ["DAY","NIGHT"] if p.startswith("E_") else ["DAY"]):
                data.append(dict(path=p,den=r.den,source_id=r.source_id,session=session,i=r.ticker,
                                 reason="filtered",own="none",state=r.state,selected=False,allowed=False,
                                 active_at_1750=False,active_at_1820=False,weekdays=0,closed_same=False))
    z=pd.concat([z,pd.DataFrame(flags,index=z.index)],axis=1)
    f=pd.DataFrame(data,columns=["path",*COLUMNS])
    for col in TIMES:
        f[col]=pd.to_datetime(f[col])
    for col in VALUES:
        f[col]=f[col].astype(float)
    dates=pd.to_datetime([str(y)+"-05-01" for y in YEARS])
    panel=pd.MultiIndex.from_product([dates,SYMBOLS],names=["den","ticker"]).to_frame(index=False)
    panel=panel.assign(X=0.,K=0.,net=0.,eksp=0.)
    abc=family(dict.fromkeys(m.PATHS,panel),actor)
    abc.update(match=match(z,pd.DataFrame(columns=["path","part"]),actor),earnings={},
               decision=dict(A=dict(stage="INSUFFICIENT",money=dict.fromkeys(range(202),None),
                                    unstable=[],insufficient=[])))
    daily=panel[["ticker"]].rename(columns={"ticker":"t"}).assign(d=panel.den.dt.strftime("%Y-%m-%d"))
    regimes=daily.assign(regime="a",vol="a",liq="a")
    daily=pd.concat([daily.assign(i=j) for j in range(25)],ignore_index=True)
    daily=daily.assign(**dict.fromkeys([*FIELDS,"u","exp","buy","sell"],0.))
    empty=pd.DataFrame(columns="i t entry exit net xs fee".split())
    primary=dict(F=f,I=index,W=pd.DataFrame({"n":range(1032)}),D=daily,H=daily.assign(h=0),R=regimes,
                 T=empty,J=pd.DataFrame(columns=["i"]),P=pd.DataFrame({"n":range(8100)}))
    for k in ("S","V","C","O"):
        primary[k]=pd.DataFrame()
    ranks=pd.DataFrame(columns=["path",*RANKS])
    tables={"review/rights.parquet":z,"review/panels.parquet":pd.concat([panel.assign(path=p) for p in m.PATHS]),
            "review/support.parquet":pd.DataFrame({"i":range(242)}),"review/ranks.parquet":ranks,
            "review/holds.parquet":None,"prefix":None,"rate":pd.DataFrame(dict(date=dates,rate=0.))}
    scores={"S6-07:"+p:{"primary":dict(**dict.fromkeys(summary.METRICS.split(),0),years={})}
            for p in ("CTRL",*m.PATHS)}
    monkeypatch.setattr(summary,"location",lambda files,p,k:k)
    monkeypatch.setattr(summary,"read",lambda root,files,k:json.dumps(abc if k=="review/family.json" else scores))
    monkeypatch.setattr(summary,"table",lambda root,files,k:tables[k])
    result=summary.summarize(None,None,primary,None)
    assert len(result)==51 and len(result["effects"])==123*13
    assert result["trimmed"].sharpe.eq(0.).all()
    assert result["threshold"].target.isna().all()

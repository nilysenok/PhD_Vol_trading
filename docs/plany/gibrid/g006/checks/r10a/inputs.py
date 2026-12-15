"""Prefix-limited R10A reader. Refuses I/O before explicit admission."""
from hashlib import sha256
from pathlib import Path
import pandas as pd
from synthetic import PROJECT,HERE,run
from model import NAMES,features

DOC=HERE.parents[2]
PEER=PROJECT.parent/"PhD_Vol_trading_gl3v_xgb"
SOURCE=PEER/"data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet"
BARS=PEER/"moex_discovery/data/dataset_final/01_stocks/candles_10m"
COLUMNS="timestamp open high low close volume".split()
START=pd.Timestamp("2014-01-01")
EXPECTED={"2016-12-31":(10955,"48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b"),
          "2018-12-31":(19557,"71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc")}
ADMITTED=True

def digest(frame):
    return sha256(pd.util.hash_pandas_object(frame,index=False).values.tobytes()).hexdigest()

def verified():
    run()
    if not ADMITTED:raise PermissionError("Waiting for authorization")
    assert sha256((DOC/"proverka/early_519/INPUTS.csv").read_bytes()).hexdigest()=="60ef8ba474bb7fd963fdee6cb34f3259473d47723393c3591d5ea19e6159ba39"
    manifest=pd.read_csv(DOC/"deep_530/sources.csv")
    subset=manifest.loc[manifest.end.isin(EXPECTED),["end","ticker","rows","sha256"]].sort_values(["end","ticker"])
    assert len(subset)==34
    assert sha256(subset.to_csv(index=False,lineterminator="\n").encode()).hexdigest()=="cfc5d5806c25863b739d6e261638a2f66907716a3ba93d68d18aa9c6aadd5516"
    expected=subset.set_index(["end","ticker"])
    checked=[];result={}
    for end,(n,sha) in EXPECTED.items():
        until=pd.Timestamp(end)
        assert until in (pd.Timestamp("2016-12-31"),pd.Timestamp("2018-12-31"))
        stop=until+pd.Timedelta(days=1)
        p=pd.read_parquet(SOURCE,columns=["ticker","date","rv"],filters=[("date",">=",START),("date","<=",until)])
        p=p.sort_values(["ticker","date"]).reset_index(drop=True)
        assert p.date.between(START,until).all() and set(p.ticker)==set(NAMES) and not p.duplicated(["ticker","date"]).any()
        assert len(p)==n and digest(p)==sha and (p.rv>=0).all()
        checked.append((end,"S01_RV_P000","ALL",n,sha))
        result[end]={}
        for name in NAMES:
            t=pd.read_parquet(BARS/f"{name}.parquet",columns=COLUMNS,filters=[("timestamp",">=",START),("timestamp","<",stop)])
            assert t.timestamp.is_unique and t.timestamp.ge(START).all() and t.timestamp.lt(stop).all()
            t=t.astype({k:"float64" if k!="timestamp" else "datetime64[ns]" for k in COLUMNS})
            t.insert(0,"ticker",name)
            t=t.sort_values("timestamp").reset_index(drop=True)
            reg=expected.loc[(end,name)]
            assert len(t)==reg.rows and digest(t)==reg.sha256,(name,end)
            checked.append((end,"BARS_S02_P000",name,len(t),reg.sha256))
            result[end][name]=(p.loc[p.ticker==name].set_index("date").rv.to_dict(),t)
    pd.DataFrame(checked,columns=["end","source","ticker","rows","sha256"]).to_csv(HERE/"SHA.csv",index=False)
    print("S01_RV_P000 2, BARS_S02_P000 34 verified")
    return result

def grids():
    by_year=verified()
    earlier={}; first=[]
    for end,group in by_year.items():
        year=int(end[:4]); prepared={}
        for name,(rv,table) in group.items():
            intraday={}
            for stamp,o,c in table[["timestamp","open","close"]].itertuples(index=False,name=None):
                if not (stamp.second or stamp.microsecond or stamp.nanosecond):
                    intraday.setdefault(stamp.normalize(),[]).append((stamp.hour*60+stamp.minute,o,c))
            axis=list(rv)
            rows=features(name,axis,rv,intraday)
            if year==2016:earlier[name]=rows
            else:assert rows[:len(earlier[name])]==earlier[name]
            for at in (5,22,63,len(rows)//2,len(rows)-1):
                t=axis[at]
                trimmed=features(name,axis[:at+1],{d:x for d,x in rv.items() if d<t},
                                 {d:x for d,x in intraday.items() if d<t})
                assert trimmed==rows[:at+1]
            first.append(dict(end=end,ticker=name,d=next((r["d"] for r in rows if not r["M"]),None),
                              R=next((r["t"] for r in rows if r["R"] is not None),None),
                              support=next((r["t"] for r in rows if r["support"]),None)))
            prepared[name]=(rows,rv)
        yield year,prepared
    pd.DataFrame(first).to_csv(HERE/"first.csv",index=False)

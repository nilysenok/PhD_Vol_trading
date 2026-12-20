"""One causal snapshot per symbol and date. No real data loader."""
import json
import numpy as np
import pandas as pd
import binary_s605
import fractions_s605
from fields_s605 import BRANCHES,STEPS,blank
from source01 import Callbacks as Original,execute,require,SYMBOLS,YEARS,STEP,REF
from c114_votes import EVENTS,first_damage

NAMES=("REF",*BRANCHES)
ARM=("CTRL",*NAMES)
IDS=tuple("S6-05:"+p for p in ARM)
START=pd.Timestamp("2015-01-01")
STOP=pd.Timestamp("2021-12-31")
QUOTES=["open","high","low","close","volume"]
FIELDS=("ticker den source_id at bar missing zero first_bad C34 C45 C46".split()+
        list(blank())+[k+"_minute" for k in STEPS])


def indexed(b,dates):
    stamps=pd.DatetimeIndex(b.vremya)
    clock=dates.to_numpy()[:,None]+np.arange(600,1070,10).astype("timedelta64[m]")[None,:]
    mapping=stamps.get_indexer(clock.ravel()).reshape(len(dates),47)
    data=b[QUOTES].to_numpy(float)
    for d,slots in zip(dates,mapping):
        tape=[(600+10*i,*data[j].tolist()) for i,j in enumerate(slots) if j>=0]
        yield d,slots.tolist(),binary_s605.solve(tape)


def chronological(b,dates):
    records=enumerate(b[["vremya",*QUOTES]].itertuples(index=False,name=None))
    rec=next(records,None)
    for d in dates:
        first=d+pd.Timedelta(hours=10)
        boundary=d+pd.Timedelta(minutes=1070)
        slots=[-1]*47
        tape=[]
        while rec is not None and rec[1][0]+STEP<=boundary:
            idx,(at,*bars)=rec
            if at>=first and (at-first)%STEP==pd.Timedelta(0):
                k=(at-first)//STEP
                slots[k]=idx
                tape.append((int(at.hour*60+at.minute),*bars))
            rec=next(records,None)
        yield d,slots,fractions_s605.solve(tape)


def paper(ticker,b,dates,role):
    times=pd.DatetimeIndex(b.vremya)
    require(ticker in SYMBOLS and len(b) and not times.hasnans and times.tz is None and
            times.min()>=pd.Timestamp("2014-01-01") and times.max()+STEP<=STOP and
            times.is_monotonic_increasing and times.is_unique and
            first_damage({ticker:b}) is None,"invalid paper")
    source={"author":indexed,"independent":chronological}[role]
    for d,slots,(r,defects,trace) in source(b,dates):
        ident="S605|"+ticker+"|"+d.strftime("%Y%m%d")
        r.update(ticker=ticker,den=d,source_id=ident,at=d+pd.Timedelta(minutes=1070),bar=slots[46])
        for k in (34,45,46):
            r["C"+str(k)]=float(b.close.iat[slots[k]]) if slots[k]>=0 else np.nan
        for key in STEPS:
            if r[key]==-9:
                r[key]=-1
            r[key+"_minute"]=610+10*r[key] if r[key]>=0 else -1
        require(set(r)==set(FIELDS) and len(slots)==47 and slots.count(-1)==r["missing"] and
                len(trace)==13*int(r["ALL"]) and len(defects[1])==r["zero"],"feature inventory")
        yield r,(ident,",".join(map(str,slots)),json.dumps(defects,separators=(",",":")),
                 json.dumps(trace,separators=(",",":")))


def generate(role,contexts,calendar):
    require(set(contexts)==set(SYMBOLS),"universe")
    dates=pd.DatetimeIndex(calendar)
    require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.normalize().equals(dates) and dates.max()<STOP,"calendar")
    dates=dates[(dates>=START)&(dates.dayofweek<5)]
    rows,proof=[],[]
    for name in SYMBOLS:
        for record,trace in paper(name,contexts[name]["bars"],dates,role):
            rows.append(record)
            proof.append(trace)
    features=pd.DataFrame(rows,columns=FIELDS).astype({k:float for k in ("F","U","J","LJ")})
    require(len(features)==17*len(dates)>0 and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=["source_id","slots","defects","trace"]))


def route(base,p):
    require(p in NAMES[1:],"branch")
    f = base["opportunities"]
    e = f.loc[f[p],["ticker","source_id","bar","at","den","F"]].copy()
    require((e.bar>=0).all() and (e.F>0).all(),"incomplete decision")
    e = e.rename(columns=dict(den="signal_date",at="signal_time",F="L_star"))
    e["signal_start"] = e.signal_time-STEP
    e["admission_ready"] = True
    e["strategy"] = "S6"
    e["reason"] = p
    e["Q0"] = np.nan
    return e[EVENTS].reset_index(drop=True)


class Callbacks(Original):
    def call(self,p):
        require(len(self.used)<len(ARM) and ARM[len(self.used)]==p,"S6-05 callback order")
        if p in ("CTRL","REF"):
            return super().call(p)
        self.used.append(p)
        lib = self.lib
        m = self.market
        if self.features is None:
            self.features = generate(self.role,self.cache.contexts,m["dni"])
        tables = self.features.copy()
        try:
            events = tables["events"] = route(tables,p)
            positions,evidence = execute(self.role,self.cache.contexts,events)
            tables.update(evidence)
            # Independent reducer also supplies generic event stubs. Preserve the actual decisions.
            tables = {**lib.assemble(m,positions),**tables}
            require(list(tables["events"])==EVENTS,"event schema")
            tables["source_calendar"] = pd.DataFrame(dict(date=m["dni"]))
            view = dict(tables=tables,market=m,metadata=dict(policy_id="S6-05:"+p,offset=0,
                policy_years=list(YEARS),input_arrays=lib.input_proof(m),input_bar_inventory=lib.input_inventory(m),
                source_digest=lib.digest({t:b[list(lib.SOURCE_FIELDS)] for t,b in sorted(m["bary"].items())}),
                feature_version="S6-05:v1"))
            lib.rate_evidence(view)
            return dict(views={"primary":view})
        except BaseException as e:
            e.s605_partial = tables
            raise

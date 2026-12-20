"""Fresh S6-02 source and callback. No history loader."""
import json
import numpy as np
import pandas as pd

import binary_s602
import fractions_s602
from source01 import Callbacks as Original,execute,require,SYMBOLS,YEARS,STEP,REF
from c114_votes import EVENTS,first_damage

NAMES = ("REF","ALL","N","MA","A","TT","BT","TZ","BZ","RC","C")
ARM = ("CTRL",*NAMES)
IDS = tuple("S6-02:"+p for p in ARM)
START = pd.Timestamp("2015-01-01")
STOP = pd.Timestamp("2021-12-31")
QUOTES = ["open","high","low","close","volume"]
MASK = [p+"_"+g for p in ("TT","BT","TZ","BZ") for g in ("M","L")]
FIELDS = ("ticker den source_id at bar state missing zero first_bad U F C0 M9 M10 L9 "
          "distance votes vote9 last_vote i k last up E").split()+MASK+[k+"_ties" for k in MASK]+list(NAMES[1:])


def indexed(b,dates):
    """Retrieve scheduled times individually, using -1 for each missing bar."""
    stamps = pd.DatetimeIndex(b.vremya)
    plan = dates.to_numpy()[:,None]+np.arange(600,1070,10).astype("timedelta64[m]")[None,:]
    mapping = stamps.get_indexer(plan.ravel()).reshape(len(dates),47)
    data = b[QUOTES].to_numpy(float)
    for d,vector in zip(dates,mapping):
        tape = [(600+i*10,*data[x].tolist()) for i,x in enumerate(vector) if x>=0]
        yield d,vector.tolist(),binary_s602.solve(tape)


def chronological(b,dates):
    """Walk the time ordered tape independently and consume only known closes."""
    rows = enumerate(b[["vremya",*QUOTES]].itertuples(index=False,name=None))
    item = next(rows,None)
    for day in dates:
        left = day+pd.Timedelta(hours=10)
        right = day+pd.Timedelta(hours=17,minutes=50)
        tape = []
        vector = [-1]*47
        while item is not None and item[1][0]+STEP<=right:
            idx,(when,o,h,l,c,v) = item
            elapsed = when-left
            if elapsed>=pd.Timedelta(0) and elapsed%STEP==pd.Timedelta(0):
                num = int(elapsed//STEP)
                vector[num] = idx
                tape.append((when.hour*60+when.minute,o,h,l,c,v))
            item = next(rows,None)
        yield day,vector,fractions_s602.solve(tape)


def paper(ticker,b,dates,role):
    require(ticker in SYMBOLS and len(b) and not b.vremya.isna().any()
            and b.vremya.min()>=pd.Timestamp("2014-01-01") and b.vremya.max()+STEP<=STOP
            and first_damage({ticker:b}) is None,"invalid paper")
    source = {"author":indexed,"independent":chronological}[role]
    for d,slots,(result,placement) in source(b,dates):
        ident = "S602|"+ticker+"|"+d.strftime("%Y%m%d")
        pos = slots[-1]
        record = dict(ticker=ticker,den=d,source_id=ident,at=d+pd.Timedelta(minutes=1070),bar=pos,
                      C0=b.close.iat[pos] if pos>=0 else np.nan,**result)
        record.setdefault("last_vote",False)
        for k in ("i","k","last","vote9","votes","up",*(m+"_ties" for m in MASK)):
            record.setdefault(k,-1)
        for k in MASK:
            record[k] = str(record[k]) if k in record else ""
        require(set(record)<=set(FIELDS) and (len(placement)==35)==record["ALL"],"feature inventory")
        yield record,(ident,",".join(map(str,slots)),json.dumps(placement,separators=(",",":")))


def generate(role,contexts,calendar):
    require(set(contexts)==set(SYMBOLS),"universe")
    dates = pd.DatetimeIndex(calendar)
    require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.normalize().equals(dates) and dates.max()<STOP,"calendar")
    dates = dates[(dates>=START)&(dates.dayofweek<5)]
    rows,proof = [],[]
    for name in SYMBOLS:
        for record,trace in paper(name,contexts[name]["bars"],dates,role):
            rows.append(record)
            proof.append(trace)
    features = pd.DataFrame(rows,columns=FIELDS)
    require(len(features)==17*len(dates)>0 and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=["source_id","slots","placements"]))


def route(base,p):
    require(p in NAMES[1:],"branch")
    f = base["opportunities"]
    e = f.loc[f[p],["ticker","source_id","bar","at","den","U"]].copy()
    require((e.bar>=0).all() and (e.U>0).all(),"incomplete decision")
    e = e.rename(columns=dict(den="signal_date",at="signal_time",U="L_star"))
    e["signal_start"] = e.signal_time-STEP
    e["admission_ready"] = True
    e["strategy"] = "S6"
    e["reason"] = p
    e["Q0"] = np.nan
    return e[EVENTS].reset_index(drop=True)


class Callbacks(Original):
    def call(self,p):
        require(len(self.used)<len(ARM) and ARM[len(self.used)]==p,"S6-02 callback order")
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
            view = dict(tables=tables,market=m,metadata=dict(policy_id="S6-02:"+p,offset=0,
                policy_years=list(YEARS),input_arrays=lib.input_proof(m),input_bar_inventory=lib.input_inventory(m),
                source_digest=lib.digest({t:b[list(lib.SOURCE_FIELDS)] for t,b in sorted(m["bary"].items())}),
                feature_version="S6-02:v1"))
            lib.rate_evidence(view)
            return dict(views={"primary":view})
        except BaseException as e:
            e.s602_partial = tables
            raise

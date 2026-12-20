"""Fresh S6-03 source and callback. No history loader."""
import json
import numpy as np
import pandas as pd

import binary_s603
import fractions_s603
from source01 import Callbacks as Original,execute,require,SYMBOLS,YEARS,STEP,REF
from c114_votes import EVENTS,first_damage

NAMES = ("REF","ALL","IN","BOUNCE","EARLY","A","UPPER","B","BASE","EQ","C")
ARM = ("CTRL",*NAMES)
IDS = tuple("S6-03:"+p for p in ARM)
START = pd.Timestamp("2015-01-01")
STOP = pd.Timestamp("2021-12-31")
QUOTES = ["open","high","low","close","volume"]
INDICES = [*binary_s603.INDICES,"q_above","z_above"]
FLAGS = ["gap","lower"]
STRINGS = ["distance","q_exact","z_exact","max_share"]
FIELDS = ("ticker den source_id at bar e e_in_calendar e_missing e_zero e_first_bad "
          "state missing zero first_bad F U e_close O0 C0 C46 q_side z_side below over quarter").split()
FIELDS += INDICES+[p+"_minute" for p in INDICES]+STRINGS+FLAGS+list(NAMES[1:])


def indexed(b,dates):
    """Align the scheduled start timestamps directly to immutable row numbers."""
    stamps = pd.DatetimeIndex(b.vremya)
    previous = dates-pd.offsets.BDay(1)
    def grid(days,m):
        clock = days.to_numpy()[:,None]+np.arange(m,1070,10).astype("timedelta64[m]")[None,:]
        return stamps.get_indexer(clock.ravel()).reshape(len(dates),-1)
    data = b[QUOTES].to_numpy(float)
    def bars(ids,start):
        return [(start+i*10,*data[x].tolist()) for i,x in enumerate(ids) if x>=0]
    for e,d,pr,now in zip(previous,dates,grid(previous,900),grid(dates,600)):
        yield d,e,pr.tolist()+now.tolist(),binary_s603.solve(bars(pr,900),bars(now,600))


def chronological(b,dates):
    """Consume only rows closed by the decision and retain the previous weekday, including warm-up."""
    rows = enumerate(b[["vremya",*QUOTES]].itertuples(index=False,name=None))
    item = next(rows,None)
    known = {}
    for d in dates:
        e = d-pd.Timedelta(days=3 if d.weekday()==0 else 1)
        close = d+pd.Timedelta(minutes=1070)
        known = {t:items for t,items in known.items() if t==e}
        while item is not None and item[1][0]+STEP<=close:
            idx,(when,o,h,l,c,v) = item
            minute = when.hour*60+when.minute
            day = when.normalize()
            if day in (d,e) and 600<=minute<=1060 and (when-day)%STEP==pd.Timedelta(0):
                known.setdefault(day,{})[minute]=(idx,(minute,o,h,l,c,v))
            item = next(rows,None)
        slots = []
        windows = []
        for date,start in ((e,900),(d,600)):
            bars = known.get(date,{})
            tape = []
            for t in range(start,1070,10):
                if t in bars:
                    idx,row = bars[t]
                    tape.append(row)
                else:
                    idx = -1
                slots.append(idx)
            windows.append(tape)
        yield d,e,slots,fractions_s603.solve(*windows)


def paper(ticker,b,dates,role,calendar=None):
    require(ticker in SYMBOLS and len(b) and not b.vremya.isna().any()
            and b.vremya.min()>=pd.Timestamp("2014-01-01") and b.vremya.max()+STEP<=STOP
            and first_damage({ticker:b}) is None,"invalid paper")
    source = {"author":indexed,"independent":chronological}[role]
    calendar = set(dates if calendar is None else calendar)
    for d,e,slots,(result,trace) in source(b,dates):
        ident = "S603|"+ticker+"|"+d.strftime("%Y%m%d")
        def price(field,index):
            pos = slots[index]
            return b[field].iat[pos] if pos>=0 else np.nan
        r = dict(ticker=ticker,den=d,source_id=ident,at=d+pd.Timedelta(minutes=1070),
                 bar=slots[-1],e=e,e_in_calendar=e in calendar,e_close=price("close",16),
                 O0=price("open",17),C0=price("close",17),C46=price("close",-1),**result)
        for key in FLAGS:
            r.setdefault(key,False)
        for key in STRINGS:
            r.setdefault(key,"")
        for key in ("quarter","below","over"):
            r.setdefault(key,-1)
        for key in ("q_side","z_side"):
            r.setdefault(key,-2)
        for field,index in (("q_above",3),("z_above",4)):
            r[field]=next((row[0] for row in trace if row[index]>0),-1)
        for key in INDICES:
            i = r.setdefault(key,-1)
            r[key+"_minute"] = 610+10*i if i>=0 else -1
        require(set(r)<=set(FIELDS) and len(slots)==64 and slots[:17].count(-1)==r["e_missing"]
                and slots[17:].count(-1)==r["missing"] and
                len(trace)==(47-r["j"] if r["j"]>=0 else 0),"feature inventory")
        yield r,(ident,",".join(map(str,slots)),json.dumps(trace,separators=(",",":")))


def generate(role,contexts,calendar):
    require(set(contexts)==set(SYMBOLS),"universe")
    dates = pd.DatetimeIndex(calendar)
    require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.normalize().equals(dates) and dates.max()<STOP,"calendar")
    dates = dates[(dates>=START)&(dates.dayofweek<5)]
    rows,proof = [],[]
    for name in SYMBOLS:
        for record,trace in paper(name,contexts[name]["bars"],dates,role,calendar):
            rows.append(record)
            proof.append(trace)
    features = pd.DataFrame(rows,columns=FIELDS)
    require(len(features)==17*len(dates)>0 and features.source_id.is_unique,"coverage")
    return dict(opportunities=features,prefix=pd.DataFrame(proof,columns=["source_id","slots","trace"]))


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
        require(len(self.used)<len(ARM) and ARM[len(self.used)]==p,"S6-03 callback order")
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
            view = dict(tables=tables,market=m,metadata=dict(policy_id="S6-03:"+p,offset=0,
                policy_years=list(YEARS),input_arrays=lib.input_proof(m),input_bar_inventory=lib.input_inventory(m),
                source_digest=lib.digest({t:b[list(lib.SOURCE_FIELDS)] for t,b in sorted(m["bary"].items())}),
                feature_version="S6-03:v1"))
            lib.rate_evidence(view)
            return dict(views={"primary":view})
        except BaseException as e:
            e.s603_partial = tables
            raise

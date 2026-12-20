"""S6-06 in-memory role callbacks. The original C118 control and reference stay untouched."""
import numpy as np
import pandas as pd
from source01 import Callbacks as Original,LEDGER
from events_s606 import ARM,IDS,NAMES,YEARS,SYMBOLS,require,generate,route,STEP
import calendar_s606
import stream_s606

SCHEMAS=dict(decisions="ticker source_id bar decision_time action selected reason live_day sold submitted prior".split(),
             orders="ticker source_id bar status open_bar first stop common_status".split(),ledger=LEDGER,
             campaigns=("ticker source_id session entry_bar entered cap trigger_bar triggered due exit_bar sold_at "
                        "sixth weekdays over6 beyond_time own").split())


def index(role,contexts):
    factory={"author":lambda b:pd.DatetimeIndex(b.vremya),"independent":stream_s606.OpeningIndex}[role]
    return {ticker:factory(x["bars"]) for ticker,x in contexts.items()}


def execute(role,contexts,events,clocks=None):
    fn={"author":calendar_s606,"independent":stream_s606}[role].simulate
    positions={}
    groups={k:[] for k in SCHEMAS}
    horizon=max(v["bars"].vremya.iat[-1] for v in contexts.values())+STEP
    for ticker in SYMBOLS:
        frame=contexts[ticker]["bars"]
        part=events.loc[events.ticker==ticker]
        if len(part):
            require(part.bar.is_monotonic_increasing and part.bar.is_unique,"sequence")
            actual=frame.vremya.to_numpy()[part.bar.to_numpy(dtype=int)]+STEP.to_timedelta64()
            expected=part.signal_date+pd.to_timedelta(np.where(part.session=="DAY",690,1070),unit="m")
            require(part.session.isin(["DAY","NIGHT"]).all() and (actual==part.signal_time.to_numpy()).all()
                    and expected.equals(part.signal_time),"scheduled close")
            positions[ticker],bundle=fn(frame,part,ticker,horizon,None if clocks is None else clocks[ticker])
            for name,rows in zip(groups,bundle):
                groups[name].extend(rows)
        else:
            positions[ticker]=np.zeros(len(frame))
    tables={k:pd.DataFrame(groups[k],columns=value) for k,value in SCHEMAS.items()}
    for key in ("selected","live_day","sold","submitted","prior"):
        tables["decisions"][key]=tables["decisions"][key].astype(bool)
    require(len(tables["decisions"])==len(events) and len(tables["campaigns"])==
            int((tables["orders"].status=="filled").sum()),"order conservation")
    return positions,tables


class Callbacks(Original):
    def call(self,p):
        require(len(self.used)<len(ARM) and ARM[len(self.used)]==p,"S6-06 order")
        if p in ("CTRL","REF"):
            result=super().call(p)
            if p=="REF":
                self.evening=result["views"]["primary"]["tables"]["events"].copy()
            return result
        self.used.append(p)
        lib=self.lib
        m=self.market
        if self.features is None:
            self.features=generate(self.role,self.cache.contexts,m["dni"])
            self.clocks=index(self.role,self.cache.contexts)
        tables=self.features.copy()
        try:
            events=tables["events"]=route(tables,p,self.evening)
            positions,evidence=execute(self.role,self.cache.contexts,events,self.clocks)
            tables.update(evidence)
            tables={**lib.assemble(m,positions),**tables}
            tables["source_calendar"]=pd.DataFrame(dict(date=m["dni"]))
            view=dict(tables=tables,market=m,metadata=dict(policy_id="S6-06:"+p,offset=0,
                 policy_years=list(YEARS),input_arrays=lib.input_proof(m),input_bar_inventory=lib.input_inventory(m),
                 source_digest=lib.digest({t:b[list(lib.SOURCE_FIELDS)] for t,b in sorted(m["bary"].items())}),
                 feature_version="S6-06:v1"))
            lib.rate_evidence(view)
            return dict(views={"primary":view})
        except BaseException as e:
            e.s606_partial=tables
            raise

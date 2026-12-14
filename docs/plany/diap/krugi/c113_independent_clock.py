"""Own lazy Jan/single-clean-cold-July BG snapshot state, terminal error cache."""
from datetime import datetime
import json
from c113_independent_support import support
from c113_independent_models import fit
from c113_independent_teacher import label


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


class Clock:
    def __init__(self):
        self.snapshots={};self.supports={};self.background={};self.days={};self.fitrows={};self.errors={}

    def request(self,cutoff,strategy,market,cache,generated):
        key=(strategy,cutoff)
        if key in self.errors:raise self.errors[key]
        if key in self.snapshots:return self.snapshots[key]
        try:
            evidence=support(market['bary'],strategy,cutoff)
            selected=[]
            for row in evidence['selected']:
                ticker=row[0];identifier=ticker+'|'+row[1];item=(strategy,identifier)
                if item not in self.background:
                    source_bars=set(generated[ticker]['events'].bar.tolist())
                    public,days,fitted=label(cache.contexts[ticker],row,strategy,market,source_bars)
                    self.background[item],self.days[item],self.fitrows[item]=public,days,fitted
                selected.append(self.fitrows[item])
            snapshot=fit(selected,strategy,cutoff.to_pydatetime())
            self.supports[key]=evidence['counts'];self.snapshots[key]=snapshot
            return snapshot
        except BaseException as error:
            self.errors[key]=error
            raise

    def get(self,at,strategy,market,cache,generated):
        jan=at.normalize().replace(month=1,day=1)
        current=self.request(jan,strategy,market,cache,generated)
        jul=jan.replace(month=7)
        if current['status']=='COLD' and at>=jul:
            current=self.request(jul,strategy,market,cache,generated)
        return current

    def records(self,strategy):
        keys=sorted(k for k in self.snapshots if k[0]==strategy)
        snapshots=[dict(cutoff=k[1].isoformat(),payload=canonical(self.snapshots[k])) for k in keys]
        labels=[v for (s,_),v in self.background.items() if s==strategy]
        labels.sort(key=lambda r:(r['start'],r['ticker']))
        days=[d for (s,_),part in self.days.items() if s==strategy for d in part]
        days.sort(key=lambda r:(r['id'],r['day']))
        return snapshots,labels,days,[self.supports[k] for k in keys]

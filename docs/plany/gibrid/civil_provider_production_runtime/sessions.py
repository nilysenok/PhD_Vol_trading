"""Independent complete personal session calendar; never passed to feature API."""
from bisect import bisect_right
from datetime import date,datetime,timedelta
from hashlib import sha256
from types import MappingProxyType
from .clock import Policy
from .engine import Stop,opaque,canonical

class Sessions:
    def __init__(self,names,dates,start,stop,snapshot_sha256):
        opaque(snapshot_sha256)
        if set(dates)!=set(names) or not isinstance(start,date) or start>stop:raise Stop('STOP_SESSION_SCOPE')
        self.names=tuple(names);self.start=start;self.stop=stop
        rows={name:tuple(dates[name]) for name in names}
        if any(tuple(sorted(set(ds)))!=ds or any(not isinstance(d,date) or isinstance(d,datetime) or not start<=d<=stop for d in ds) for ds in rows.values()):raise Stop('STOP_SESSION_CALENDAR')
        self.rows=MappingProxyType(rows);self.snapshot=snapshot_sha256
        self.sha256=sha256(canonical((snapshot_sha256,str(start),str(stop),{n:[str(d) for d in rows[n]] for n in names}))).hexdigest()
    def verify(self):
        current=sha256(canonical((self.snapshot,str(self.start),str(self.stop),{n:[str(d) for d in self.rows[n]] for n in self.names}))).hexdigest()
        if current!=self.sha256:raise Stop('STOP_SESSION_MANIFEST_MUTATION')
    def verify_prefix(self,provider,barrier):
        self.verify()
        if provider.policy==Policy.DATED and (self.start>provider.history_start or barrier.day-timedelta(days=1)>self.stop):raise Stop('STOP_DATED_SESSION_COVERAGE_UNKNOWN')
        if provider.names!=self.names or provider.snapshot!=self.snapshot:raise Stop('STOP_SESSION_SOURCE_BINDING')
        receipts=provider.engine.snapshot_receipts()
        for (day,name) in receipts:
            if day not in self.rows[name]:raise Stop('STOP_RECEIPT_WITHOUT_SESSION_PROOF')
        if provider.policy==Policy.DATED:
            expected={(d,n) for n,ds in self.rows.items() for d in ds if d<barrier.day}
            if set(receipts)!=expected:raise Stop('STOP_DATED_PREFIX_INCOMPLETE')
    def target(self,origin,name,h,quarter_end):
        if quarter_end>self.stop:raise Stop('STOP_SESSION_COMPLETENESS_UNKNOWN')
        ds=self.rows[name]
        if origin not in ds:raise Stop('STOP_NATIVE_ORIGIN_SESSION_UNKNOWN')
        index=bisect_right(ds,origin)+h-1
        return ds[index] if index<len(ds) and ds[index]<=quarter_end else None
    def bindings(self,branch):
        self.verify()
        result=[]
        for name,ds in self.rows.items():
            for i,origin in enumerate(ds):
                for h in (1,5,22):
                    if i+h<len(ds):result.append(((branch,str(origin),name,h),str(ds[i+h])))
        return result

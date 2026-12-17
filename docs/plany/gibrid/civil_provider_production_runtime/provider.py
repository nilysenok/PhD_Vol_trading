"""Concrete two-barrier provider over sealed receipt validation and issue ledger."""
from hashlib import sha256
from datetime import date,timedelta
from ..civil_provider_production.calendar import domain,schedule
from .clock import Kind,Policy
from .engine import CivilProvider,Stop,utc,opaque,canonical

class Provider:
    def __init__(self,branch,names,universe_sha256,manifest,history_start):
        if not isinstance(history_start,date):raise Stop('STOP_PRIOR_HISTORY_SCOPE')
        self.history_start=history_start
        manifest.verify();snapshot_sha256=manifest.snapshot;policy=manifest.policy
        if tuple(names)!=manifest.names:raise Stop('STOP_MANIFEST_UNIVERSE')
        opaque(universe_sha256);opaque(snapshot_sha256)
        if not isinstance(policy,Policy):raise Stop('STOP_AVAILABILITY_POLICY')
        if sha256(__import__('json').dumps(tuple(names),separators=(',',':')).encode()).hexdigest()!=universe_sha256:raise Stop('STOP_UNIVERSE_BINDING')
        self.engine=CivilProvider(branch,names,*domain(branch))
        self.manifest=manifest;self.snapshot=snapshot_sha256;self.policy=policy;self.jumps={};self.audit=[];self.last=None
        self._config=(branch,tuple(names),universe_sha256,snapshot_sha256,policy.value,manifest.sha256,str(history_start))
        self._seal=sha256(canonical(self._config)).hexdigest()
    @property
    def names(self):return self.engine.names
    @property
    def branch(self):return self.engine.branch
    def verify(self):
        if sha256(canonical((self.branch,self.names,self._config[2],self.snapshot,self.policy.value,self.manifest.sha256,str(self.history_start)))).hexdigest()!=self._seal:raise Stop('STOP_ROUTER_CONFIG_MUTATION')
        self.manifest.verify()
        self.engine._ensure()
        if set(self.jumps)!=set(self.engine._bars):raise Stop('STOP_JUMP_RECEIPT_SET_MUTATION')
        receipts=self.engine.snapshot_receipts()
        for key,(jump,body) in self.jumps.items():
            r=receipts.get(key)
            if r is None or r.body_sha256!=body:raise Stop('STOP_JUMP_BINDING_MUTATION')
            expected=sha256(canonical((str(r.day),r.name,float(r.value).hex(),float(jump).hex(),r.version,self.snapshot))).hexdigest()
            if expected!=body:raise Stop('STOP_JUMP_BINDING_MUTATION')
    def advance(self,barrier,source):
        try:
            self.verify();cut=barrier.receipt_cut_utc
            if self.last is not None and cut<self.last:raise Stop('STOP_ROUTER_CLOCK_REWIND')
            if barrier.day<self.engine.start or barrier.day>self.engine.stop+timedelta(days=1):raise Stop('STOP_ROUTER_SCOPE')
            if barrier.kind==Kind.FIT00 and barrier.day not in {d for d,_,_ in schedule(self.branch)}:raise Stop('STOP_OFF_SCHEDULE_FIT')
            if barrier.kind==Kind.CLOSE00 and (barrier.day.day!=1 or barrier.day.month not in (1,4,7,10) or self.engine._last!=barrier.day-timedelta(days=1)):raise Stop('STOP_CLOSE_WITHOUT_COMPLETE_QUERY_CALENDAR')
            arrivals=source.before(barrier);self.manifest.verify();old_bars=dict(self.engine._bars);old_seals=dict(self.engine._bar_seals);old_jumps=dict(self.jumps)
            try:
                for p in arrivals:
                    self.manifest.check_packet(p);r=p.receipt
                    if r.day<self.history_start:raise Stop('STOP_BAR_BEFORE_ADMITTED_PRIOR_SCOPE')
                    if p.policy!=self.policy or p.snapshot_sha256!=self.snapshot:raise Stop('STOP_MIXED_SOURCE_POLICY_VERSION')
                    if utc(r.available_from)>=cut:raise Stop('STOP_RECEIPT_AT_OR_AFTER_BARRIER')
                    self.engine._accept(r,barrier.day)
                    old=self.jumps.get((r.day,r.name));entry=(p.jump,r.body_sha256)
                    if old is not None and old!=entry:raise Stop('STOP_JUMP_REVISION')
                    self.jumps[r.day,r.name]=entry
            except Exception:
                self.engine._bars,self.engine._bar_seals,self.jumps=old_bars,old_seals,old_jumps
                raise
            if barrier.kind==Kind.ISSUE09:requests=self.engine.open_day(barrier.day)
            else:
                if self.engine._pending:raise Stop('STOP_UNSEALED_PRIOR_ISSUE')
                requests=()
            self.last=cut;self.audit.append(self.prefix_audit(barrier));return requests
        except Stop as e:self.engine._failed=str(e);raise
    def rows(self,barrier):
        self.verify();cut=barrier.receipt_cut_utc
        if self.last!=cut:raise Stop('STOP_PREFIX_WITHOUT_TYPED_BARRIER')
        return tuple(r for _,r in sorted(self.engine.snapshot_receipts().items()) if r.day<barrier.day and utc(r.available_from)<cut)
    def prefix_audit(self,barrier):
        rows=self.rows(barrier)
        return dict(kind=barrier.kind.value,cut_utc=barrier.receipt_cut_utc.isoformat(),policy=self.policy.value,
            historical_machine_ingestion_claim=False,prefix_sha256=sha256(canonical([r.body_sha256 for r in rows])).hexdigest(),rows=len(rows))
    def past(self,barrier):
        if barrier.kind not in (Kind.FIT00,Kind.ISSUE09):raise Stop('STOP_FEATURE_BARRIER_PURPOSE')
        if not self.audit or self.audit[-1]['kind']!=barrier.kind.value or self.audit[-1]['cut_utc']!=barrier.receipt_cut_utc.isoformat():raise Stop('STOP_MISSING_SEPARATE_BARRIER_AUDIT')
        import pandas as pd
        rows=[(r.name,pd.Timestamp(r.day),r.value,self.jumps[r.day,r.name][0]) for r in self.rows(barrier)]
        return pd.DataFrame(rows,columns=['ticker','date','rv','jump'])

    def origins(self,quarter):
        import pandas as pd
        period=pd.Period(quarter,freq='Q')
        start=max(period.start_time.date(),self.engine.start);stop=min(period.end_time.date(),self.engine.stop)
        return tuple(start+timedelta(days=k) for k in range((stop-start).days+1)) if start<=stop else ()

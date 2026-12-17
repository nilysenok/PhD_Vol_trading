"""Native origin receipts and session clocks; denominators remain issued packets."""
from datetime import date
from .clock import Kind
from .engine import Stop,TeacherMaterializer,TargetReceipt,quarter_end,utc

class Teachers:
    def __init__(self,provider,sessions):
        self.provider=provider;self.sessions=sessions;self.closed=set();self.audit=[]
        self.generic=TeacherMaterializer(provider.engine,{sessions.sha256:sessions.bindings(provider.branch)})
    def close(self,q,barrier,bank):
        import numpy as np
        import pandas as pd
        period=pd.Period(q,freq='Q');end=quarter_end((period.year,period.quarter))
        if barrier.kind!=Kind.CLOSE00 or barrier.day!=date.fromisoformat(str(np.datetime64(end)+np.timedelta64(1,'D'))):raise Stop('STOP_TEACHER_TYPED_CLOSE')
        if q in self.closed:raise Stop('STOP_TEACHER_REOPEN')
        self.sessions.verify_prefix(self.provider,barrier)
        receipts={};packets=[];ledger=self.provider.engine.ledger.entries();cut=barrier.at
        known=self.provider.engine.snapshot_receipts()
        for key,(issued,_) in bank.issues.items():
            origin=date.fromisoformat(key[1]);h=key[0]
            if str(pd.Period(origin,freq='Q'))!=q:continue
            y=np.full((1,17),np.nan);v=np.full((1,17),np.datetime64('NaT','D'));received=v.copy()
            for i,name in enumerate(self.provider.names):
                origin_bar=known.get((origin,name))
                if origin_bar is None or utc(origin_bar.available_from)>=utc(cut):continue
                target=self.sessions.target(origin,name,h,end)
                if target is None:continue
                bar=known.get((target,name))
                if bar is None or utc(bar.available_from)>=utc(cut):continue
                y[0,i]=bar.value;v[0,i]=np.datetime64(target)
                received[0,i]=np.datetime64(bar.available_from.astimezone(barrier.at.tzinfo).date())
                generic=ledger[(self.provider.branch,str(origin),name,h)]
                if generic.ready and generic.status=='OK':packets.append(TargetReceipt(generic.request,target,bar.body_sha256,self.sessions.sha256,bar.available_from))
            receipts[key]=dict(Y=y,v=v,received_at=received)
        accepted=self.generic.close((period.year,period.quarter),cut,packets)
        before={h:len(bank.history19[h]) for h in (1,5,22)}
        bank.close_quarter(q,receipts,np.datetime64(barrier.day))
        expected={(r.key,str(r.target_day)) for r in accepted};actual=set()
        for h,history in bank.history19.items():
            for entry in history[before[h]:]:
                for s,t,i in zip(entry[0],entry[1],entry[2]):actual.add(((self.provider.branch,str(s),self.provider.names[int(i)],h),str(t)))
        if expected!=actual:raise Stop('STOP_NATIVE_TEACHER19_KEY_PARITY')
        self.closed.add(q);self.audit.append(dict(quarter=q,cut_utc=utc(cut).isoformat(),kind=barrier.kind.value,
            native_teacher19=len(actual),origin_rule='POSITIVE_RECEIPT_NOT_POSITIVE_RV',session_clock_sha256=self.sessions.sha256))
        return accepted

"""Own transformations/clock audit of the qualified canonical PAIR API."""
from datetime import date,timedelta
from decimal import Decimal,localcontext,Context,ROUND_HALF_EVEN
from fractions import Fraction
import json
import numpy as np


class Cache:
    def __init__(self,provider):self.provider=provider;self.cache={};self.version=None
    def one(self,origin):
        key=str(np.datetime64(origin,'D'))
        if key in self.cache:return self.cache[key]
        state=self.provider.pair(date.fromisoformat(key));s=date.fromisoformat(key);cut=s-timedelta(days=2)
        assert state.origin==s and state.cutoff==cut and state.window_start==cut-timedelta(days=21)
        assert state.clock_kind=='CANONICAL_DATED_REPLAY_ASSUMPTION' and state.first_print_certified is False
        version=json.dumps(state.snapshot_versions,sort_keys=True)
        if self.version is not None:assert version==self.version
        self.version=version
        expected_coverage='FULL_REGISTERED_WINDOW' if state.window_start>=date(2014,1,1) else 'PARTIAL_REGISTERED_PREFIX'
        assert state.window_coverage==expected_coverage and state.canonical_EOD_may_revise is True
        flags=[]
        for point in (state.VIX,state.VIX3M):
            good=point.observation_date is not None and point.source_status=='POSITIVE_FINITE' and cut-timedelta(days=21)<=point.observation_date<=cut
            assert point.eligible==good;flags.append(good)
        status='PAIR_SOURCE_UNUSABLE' if not all(flags) else ('PAIR_SAME_OBSERVATION' if state.VIX.observation_date==state.VIX3M.observation_date else 'PAIR_NOT_ALIGNED')
        assert state.status.value==status
        known=status=='PAIR_SAME_OBSERVATION'
        if not known:assert state.values is None
        d=np.datetime64('NaT','D');coords=np.full(2,np.nan);c=np.full(4,np.nan);ratio=''
        if known:
            a,b=state.values.VIX,state.values.VIX3M;observed=state.values.observation_date
            assert all(isinstance(v,Decimal) and v.is_finite() and v>0 for v in (a,b))
            assert state.VIX.eligible and state.VIX3M.eligible and state.VIX.observation_date==state.VIX3M.observation_date==observed
            assert cut-timedelta(days=21)<=observed<=cut
            with localcontext(Context(prec=40,rounding=ROUND_HALF_EVEN)):
                left=a.ln();coords=np.array([float(left),float(b.ln()-left)])
            fraction=Fraction(b)/Fraction(a);ratio=f'{fraction.numerator}/{fraction.denominator}'
            elapsed=(s-date(2014,1,1)).days;age=(cut-observed).days;angle=2*np.pi*elapsed/365.25
            c=np.array([age/21,elapsed/(5*365.25),np.sin(angle),np.cos(angle)])
            d=np.datetime64(observed,'D')
        for point in (state.VIX,state.VIX3M):
            if point.observation_date is not None:
                assert point.observation_date<=cut
                assert point.age_at_cutoff_days==(cut-point.observation_date).days
                assert point.age_at_origin_days==(s-point.observation_date).days
        row=dict(known=known,coordinates=coords,c=c,ratio=ratio,date=d,status=state.status.value,
            coverage=state.window_coverage,selected_dates=[str(x.observation_date) if x.observation_date else 'NaT' for x in (state.VIX,state.VIX3M)],
            reasons=[x.eligibility_reason for x in (state.VIX,state.VIX3M)],raw_sha=[x.raw_close_sha256 or '' for x in (state.VIX,state.VIX3M)],snapshot_versions=version)
        self.cache[key]=row;return row
    def table(self,origins):
        rows=[self.one(s) for s in origins];fields=('known','coordinates','c','ratio','date','status','coverage','selected_dates','reasons','raw_sha','snapshot_versions')
        result={key:np.array([r[key] for r in rows]) for key in fields}
        result['known']=result['known'].astype(bool);result['date']=result['date'].astype('datetime64[D]')
        for key,width in (('coordinates',2),('c',4),('selected_dates',2),('reasons',2),('raw_sha',2)):result[key]=result[key].reshape(-1,width)
        return result

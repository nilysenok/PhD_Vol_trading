"""Independent ordinal/clock and exact moment algebra; artificial metadata only."""
from dataclasses import dataclass
from datetime import date,datetime,time,timedelta
from fractions import Fraction as F
from zoneinfo import ZoneInfo
import json,sys
from pathlib import Path

DOC=Path(__file__).resolve().parent
TZ=ZoneInfo('Europe/Moscow')


@dataclass(frozen=True)
class QuoteID:
    origin: date
    native_ordinal: int
    h: int
    issued_at: datetime
    issued_hash: str
    model_version: str


def pair(old,short,receipts,cut):
    assert old.h==22 and short.h==5
    for quote in (old,short):
        present=receipts.get(quote.origin)
        if present is None or present>=cut:return None
        assert quote.issued_at<present
    if short.native_ordinal-old.native_ordinal!=17:return None
    assert old.native_ordinal+22==short.native_ordinal+5
    return old.issued_hash,short.issued_hash,old.native_ordinal+22


def main():
    # Invented sessions with weekends and an extra omitted weekday.
    days=[];d=date(2020,1,6)
    while len(days)<24:
        if d.weekday()<5 and d!=date(2020,1,15):days.append(d)
        d+=timedelta(days=1)
    morning=lambda d:datetime.combine(d,time(9),TZ)
    close=lambda d:datetime.combine(d,time(23),TZ)
    old=QuoteID(days[0],0,22,morning(days[0]),'OLD_IMMUTABLE22','MODEL_A')
    late=QuoteID(days[17],17,5,morning(days[17]),'ISSUED5_AT17','MODEL_B')
    wrong=QuoteID(days[18],18,5,morning(days[18]),'CURRENT5_AT18','MODEL_B')
    receipts={d:close(d) for d in days[:18]}
    # At t17 morning only16 post-u sessions have closed. Positive t17 absent.
    assert len([d for d in days if days[0]<d<days[17]])==16
    assert pair(old,late,receipts,morning(days[17])) is None
    # After the17th post-u receipt, retrieve the EARLIER immutable quote.
    result=pair(old,late,receipts,morning(days[18]))
    assert result==('OLD_IMMUTABLE22','ISSUED5_AT17',22)
    receipts[days[18]]=close(days[18])
    assert pair(old,wrong,receipts,morning(days[19])) is None
    assert wrong.native_ordinal+wrong.h==23
    # A civil no-bar issue is not certified by merely sharing Npast.
    weekend=next(days[17]+timedelta(days=j) for j in range(1,5)
                 if (days[17]+timedelta(days=j)).weekday()>=5)
    phantom=QuoteID(weekend,17,5,morning(weekend),'CIVIL_WITHOUT_PRESENT','MODEL_B')
    assert pair(old,phantom,receipts,morning(days[-1])) is None
    equalcut=dict(receipts);equalcut[late.origin]=morning(days[18])
    assert pair(old,late,equalcut,morning(days[18])) is None
    # Exact WLS moment counterexample: same-cohort CV is direct precision risk.
    x=list(map(F,(-2,-1,0,1,2)));w=list(map(F,(1,2,1,2,1)));z=list(map(F,(2,-1,0,4,-2)))
    sw=sum(w);sx=sum(a*b for a,b in zip(w,x));sxx=sum(a*b*b for a,b in zip(w,x))
    sz=sum(a*b for a,b in zip(w,z));sxz=sum(a*b*c for a,b,c in zip(w,x,z))
    det=sw*sxx-sx*sx;alpha=(sz*sxx-sxz*sx)/det;beta=(sw*sxz-sx*sz)/det
    residual=[alpha+beta*t-v for t,v in zip(x,z)]
    assert sum(a*b for a,b in zip(w,residual))==0
    assert sum(a*b*c for a,b,c in zip(w,x,residual))==0
    for theta in (F(0),F(1,10),F(-1,5)):
        assert all(1+t*theta>0 for t in x)
        assert sum(a*b*(1+t*theta) for a,b,t in zip(w,residual,x))==0
    # Training positivity does not establish a future-query domain.
    assert 1+F(1)*F(1)>0 and 1+F(-2)*F(1)<0
    result=dict(passed=True,scope='PURE_ARTIFICIAL_ORDINAL_AND_MOMENT_ALGEBRA',
        t17_morning_only16_closed_postorigin=True,late_present_gate=True,
        retrieves_issued_t17_not_current_t18=True,offbyone_wrongtarget23_rejected=True,
        weekend_no_present_rejected=True,irregular_calendar_not_elapsed_days=True,
        receipt_at_cut_not_eligible=True,parameter_versions_retained=True,
        samecohort_WLS_exact_direct_precision_identity=True,training_positive_query_negative_counterexample=True,
        historical_quote_reads=0,Y_reads=0,quality_reads=0,numerical_HP_registered=False)
    target=DOC/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:
        with target.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent ordinal17/latePRESENT/weekend/offbyone/WLSidentity/querypositivity; data0')


if __name__=='__main__':main()

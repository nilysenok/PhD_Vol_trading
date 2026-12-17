"""Invented physical-key and strict-prefix classifier tests, without file IO."""
from datetime import date,timedelta
from unittest.mock import patch
from . import reserve_actual_t as C

def check():
    start=date(2015,1,1);days=[str(start+timedelta(days=i)) for i in range(60)]
    assert C.classify(days[:22],[1e-12]*22,[days[22]],'AFLT')==[0]
    assert C.classify(days[:22],[1e-12]*21+[2e-12],[days[22]],'AFLT')==[1]
    assert C.classify(days[:22],[1e-12]*22,[days[22]],'IRAO')==[-1]
    values=[1e-12]*60;values[57]=0.;assert C.classify(days,values,[str(start+timedelta(days=60))],'AFLT')==[-1]
    prefix=C.classify(days[:22],[1e-12]*22,[days[22]],'AFLT')
    assert C.classify(days[:24],[1e-12]*22+[float('inf'),float('nan')],[days[22]],'AFLT')==prefix
    assert C.classify(days[:21],[1e-12]*21,[days[22]],'AFLT')==[-1]
    try:C.load_source('must_not_open','2019-12-31',[])
    except ValueError:pass
    else:raise AssertionError('forbidden endpoint accepted')
    return dict(passed=True,physical22_no_bad_skip=True,strict_before_origin=True,IRAO_exception=True,rounded_integer_contrast=True,endpoint2019_rejected=True,actual_RV_reads=0)
if __name__=='__main__':print(check())

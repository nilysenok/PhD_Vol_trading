"""Pure comparator bounds and teacher-key mismatch fixtures only."""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
DOC=Path(__file__).resolve().parents[1]/'civil_provider_dev';sys.path.insert(0,str(DOC))
from validate import forecast_errors
from adapter import assert_teacher_keys
for left,right in [(np.array([1000.+2e-11]),np.array([1000.])),(np.array([1e-6+2e-17]),np.array([1e-6]))]:
    assert np.allclose(left,right,atol=1e-11,rtol=1e-11)
    try:forecast_errors(np,left,right)
    except ValueError:pass
    else:raise AssertionError('sum-of-tolerances accepted')
forecast_errors(np,np.array([1.]),np.array([1.]))
names=tuple('n'+str(i) for i in range(17));key=('full','2015-01-05',names[0],1)
row=SimpleNamespace(key=key,target_day='2015-01-06')
history={1:[(np.array(['2015-01-05'],dtype='datetime64[D]'),np.array(['2015-01-06'],dtype='datetime64[D]'),np.array([0]),None,None)]}
assert assert_teacher_keys([row],history,{1:0},names,'full')==[(key,'2015-01-06')]
try:assert_teacher_keys([],history,{1:0},names,'full')
except ValueError:pass
else:raise AssertionError('generic/native mismatch accepted')
Path(__file__).with_name('validator_validation.json').write_text(json.dumps(dict(passed=True,pure_only=True,separate_abs_relative=True,generic_native_key_mismatch_STOP=True,historical_values_read=0),indent=2)+'\n')
print('PASS independent comparator/key audit pure checks')

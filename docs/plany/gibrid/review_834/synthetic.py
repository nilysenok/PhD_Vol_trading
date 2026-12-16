"""Independent queue edge cases and direct mixture before e-diagnostics."""
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from support import queue


def direct(values):
    lam=np.arange(9)/8;result=[0.]
    for n in range(1,len(values)+1):
        capital=0.
        for k in range(1,n+1):
            factor=(1-lam[None,:])+lam[None,:]*np.asarray(values[k-1:n])[:,None]
            capital+=np.mean(np.prod(factor,axis=0))/(k*(k+1))
        result.append(float(np.log(capital+1/(n+1))))
    return np.array(result)


def logarithmic(values):
    lam=np.arange(9)/8;state=np.full(9,-np.inf);out=[0.]
    for n,value in enumerate(values,1):
        factor=(1-lam)+lam*value
        logfactor=np.full(9,-np.inf);positive=factor>0;logfactor[positive]=np.log(factor[positive])
        state=np.logaddexp(state,-np.log(n)-np.log(n+1))+logfactor
        out.append(float(np.logaddexp(logsumexp(state)-np.log(9),-np.log(n+1))))
    return np.array(out)


def main():
    values=np.array([0.,1.,2.,.4,8.,0.,1.2])
    np.testing.assert_allclose(direct(values),logarithmic(values),atol=1e-14)
    from models_v2.gl3v.gibrid.betting834 import advance,Capital
    primary=[0.];state=np.full(9,-np.inf)
    for n,value in enumerate(values,1):
        state,e=advance(state,n,value);primary.append(e)
    np.testing.assert_allclose(primary,direct(values),atol=1e-14)
    for status in ('KILLED_RAW','CENSORED_AUDIT'):
        process=Capital();process.step('VALID',2.);before=(process.n,process.log_e)
        assert not process.step('PENDING')['checked']
        assert (process.n,process.log_e)==before
        assert not process.step(status)['checked']
        if status=='KILLED_RAW':assert np.isneginf(process.log_e)
        try:process.step('VALID',2.)
        except ValueError:pass
        else:raise AssertionError('terminal restart')
    s=np.arange(np.datetime64('2015-01-19'),np.datetime64('2015-01-28'))
    names=np.array(['IRAO',*[f'N{i}' for i in range(9)]])
    calendars=[s.copy() for _ in names];rv=[np.ones(len(s)) for _ in names]
    allowed=np.ones((len(s),len(names)),bool)
    censored,_=queue(s,allowed,names,calendars,rv,'toy',2015,1)
    assert censored[0]['status']=='CENSORED_AUDIT'
    names[0]='N9'
    full,_=queue(s,allowed,names,calendars,rv,'toy',2015,1)
    assert full[0]['origin']=='2015-01-19' and full[1]['origin']=='2015-01-21'
    pending,_=queue(s,allowed,names,calendars,rv,'toy',2015,22)
    assert pending[0]['status']=='PENDING' and pending[0]['receipt']=='NaT'
    missing=calendars.copy();missing[0]=s[1:]
    killed,_=queue(s,allowed,names,missing,[np.ones(len(v)) for v in missing],'toy',2015,1)
    assert killed[0]['status']=='KILLED_RAW' and len(killed)==1
    raw=[v.copy() for v in rv];raw[0][1]=0
    killed,_=queue(s,allowed,names,calendars,raw,'toy',2015,1)
    assert killed[0]['status']=='KILLED_RAW' and len(killed)==1
    # Unknown future values change no already received prefix cohort.
    altered=[v.copy() for v in rv]
    for v in altered:v[5:]=100
    second,_=queue(s,allowed,names,calendars,altered,'toy',2015,1)
    assert full[:2]==second[:2]
    result=dict(queue_cases=6,direct_log_mixture=True,passed=True)
    Path(__file__).with_name('synthetic_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()

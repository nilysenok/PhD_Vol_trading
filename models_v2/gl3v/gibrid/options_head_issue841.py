"""Pure841 native/civil issue parity and registered post-cap support."""
import numpy as np
from .options_predict841 import predict


def issue(fitted, arrays):
    outputs = {}
    for prefix in ('query','civil'):
        outputs[prefix] = predict(fitted, *(arrays[prefix+'_'+k] for k in
            ('LJ','z','C','level','u','common_ready','joint_ready')))
    at = arrays['query_civil_index']
    np.testing.assert_array_equal(arrays['civil_s'][at], arrays['s'])
    for field in ('LJ','z','C','level','u','common_ready','joint_ready'):
        np.testing.assert_array_equal(arrays['civil_'+field][at], arrays['query_'+field])
    current, civil = outputs['query'], outputs['civil']
    projection = civil['forecasts'][:,at]
    absolute = float(np.max(abs(projection-current['forecasts']),initial=0.))
    relative = float(np.max(abs((projection-current['forecasts'])/current['forecasts']),initial=0.))
    if absolute > 1e-11 or relative > 1e-11:
        raise ValueError('841_HEAD_NATIVE_CIVIL_PROJECTION')
    np.testing.assert_array_equal(civil['ready'][at],current['ready'])
    return dict(forecasts=projection, eta=civil['eta'][:,at], query_ready=current['ready'],
        civil_forecasts=civil['forecasts'],civil_eta=civil['eta'],civil_ready=civil['ready'],
        projection_absolute=np.array(absolute),projection_relative=np.array(relative))


def support(arrays, output):
    active = arrays['active']; f = output['forecasts']; ready = output['query_ready']
    counts = np.zeros((17,3),int)
    for i in active:
        at = ready[:,i]
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            sl = abs(np.log(f[2,at,i]/f[1,at,i])) > 1e-12
            sk = abs(np.log(f[2,at,i]/f[3,at,i])) > 1e-12
        counts[i] = [at.sum(),sl.sum(),sk.sum()]
    return counts,bool(((counts[active] >= 22).all(axis=1)).sum() >= 9)


def gates(summaries):
    result=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            rows=[r for r in summaries if r['branch']==tag and r['h']==h]
            quarters=[r for r in rows if 'Q' in r['block']]
            outer=[r for r in rows if 'Q' not in r['block']]
            required=4 if tag=='full' else 12
            if len(quarters)!=required or len(outer)!=1: raise ValueError('841_HEAD_EXACT54_GATE_DOMAIN')
            wins=sum(r['passed'] for r in quarters)
            result.append(dict(branch=tag,h=h,quarters=wins,total=len(quarters),outer=outer[0]['passed'],
                passed=4*wins>=3*len(quarters) and outer[0]['passed']))
    return result

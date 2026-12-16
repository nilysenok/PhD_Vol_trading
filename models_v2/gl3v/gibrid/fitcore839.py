"""Pure K842 fit/issue state machine, no historical readers or quality."""
import numpy as np
from . import core839 as core, codec839 as codec

CERT = ('raw', 'delta', 'penalty', 'gradient_inf', 'gradient_l2',
        'iterations', 'backtracks', 'overflow_trials', 'objective_zero')


def fit_issue(arrays, ratio, control):
    active, parent = arrays['active'], arrays['query_LJ']
    cold, rankpass = bool(arrays['global_cold']), bool(arrays['rank_pass'])
    take = np.flatnonzero(arrays['selected']) if not cold else np.empty(0, int)
    ratio = np.asarray(ratio, float)
    assert len(ratio) == len(take)
    assert cold == (int(arrays['m']) < 9)
    assert np.isfinite(control).all() and (control > 0).all() and control.shape == parent.shape
    result, certs = {}, np.full((2, len(CERT)), np.nan)
    fitted, sources = np.zeros(2, bool), np.array(['COLD', 'COLD'])
    predictions = np.broadcast_to(parent, (4, *parent.shape)).copy()
    predictions[0] = control  # immutable C=V838; never fitted or modified
    uncapped, capped = np.full(predictions.shape, np.nan), np.full(predictions.shape, np.nan)
    private_component = np.full((3, *parent.shape), np.nan)
    structural = np.full(parent.shape, np.nan)
    parameters, problems, costs = {}, {}, []
    for k, rule in enumerate(('I', 'S')):
        do_fit = not cold and (rule == 'I' or rankpass)
        problem, beta = None, np.empty(0, object)
        if do_fit:
            problem = core.design(arrays['train_i'][take], arrays['train_s'][take], arrays['train_z'][take],
                arrays['train_c'][take], arrays['train_q'][take], active, rule)
            np.testing.assert_array_equal(problem['take'], np.arange(len(take)))
            np.testing.assert_array_equal(problem['weights'], arrays['weights'][take])
            np.testing.assert_array_equal(problem['counts'][active], arrays['counts'][active])
            for field in ('mu', 'nu', 'helmert'):
                np.testing.assert_array_equal(problem[field], arrays[field])
            assert problem['D'] == int(arrays['D'])
            beta, certificate = core.solve(problem['x'], ratio, problem['weights'], problem['pen'])
            certificate['objective_zero'] = float(np.dot(problem['weights'], ratio))
            assert certificate['raw'] <= certificate['objective_zero']+1.e-11*max(1., certificate['objective_zero'])
            payload = codec.encode(beta)
            beta = codec.decode(payload)
            replay = core.moments(problem['x'], ratio, problem['weights'], problem['pen'], beta)
            assert replay['raw'] == certificate['raw'] and replay['delta'] == certificate['delta']
            assert float(abs(replay['gradient']).max()) == certificate['gradient_inf'] <= 1.e-11
            parameters[rule], problems[rule] = core.unpack(beta, problem), problem
            certs[k] = [certificate[field] for field in CERT]
            fitted[k], sources[k] = True, rule
            costs.append(certificate['raw'])
        else:
            payload = codec.encode(beta)
            if not cold:
                sources[k] = 'I'  # no S fit/certificate; literal I predictor is used
        result.update({f'{rule}_{key}': value for key, value in payload.items()})
        result.update({f'design_{rule}': problem['x'] if do_fit else np.empty((0, 0)),
            f'penalty_{rule}': problem['pen'] if do_fit else np.empty(0),
            f'offsets_{rule}': problem['offsets'] if do_fit else np.empty(0, int),
            f'ids_{rule}': problem['ids'] if do_fit else np.empty(0, int)})
    if len(costs) == 2:
        assert costs[1] <= costs[0]+1.e-10*max(1., abs(costs[0]))
    if cold:
        np.testing.assert_array_equal(control, parent)
    else:
        issued = {}
        for rule in ('I', 'S'):
            params = parameters[rule] if rule in parameters else parameters['I']
            pair, details = core.predict(params, active, parent, arrays['query_z'], arrays['query_c'],
                arrays['query_q'], arrays['q0'], arrays['query_source_known'],
                arrays['query_pathreason'] == 0, arrays['query_valid'])
            for field in ('common_ready', 'private_ready', 'eligible', 'common_only', 'fallback'):
                np.testing.assert_array_equal(details[field], arrays[field])
            issued[rule] = pair, details
        predictions[1], predictions[2], predictions[3] = issued['I'][0][0], issued['S'][0][0], issued['S'][0][1]
        uncapped[1], uncapped[2:] = issued['I'][1]['uncapped'][0], issued['S'][1]['uncapped']
        capped[1], capped[2:] = issued['I'][1]['capped'][0], issued['S'][1]['capped']
        private_component[0], private_component[1:] = issued['I'][1]['private_component'][0], issued['S'][1]['private_component']
        structural = issued['S'][1]['structural_delta_contrast']
        if not rankpass:
            np.testing.assert_array_equal(predictions[1], predictions[2])
            np.testing.assert_array_equal(predictions[1], predictions[3])
    np.testing.assert_array_equal(predictions[0], control)
    np.testing.assert_array_equal(predictions[:, arrays['fallback']], np.broadcast_to(parent[arrays['fallback']], (4, int(arrays['fallback'].sum()))))
    result.update(forecasts=predictions, uncapped=uncapped, capped=capped, private_component=private_component,
        structural_delta_contrast=structural, certificate=certs, certificate_fields=np.array(CERT),
        fitted=fitted, parameter_source=sources, certificate_scope=np.array(['I' if fitted[0] else 'NONE',
            'S' if fitted[1] else ('I_ONLY' if fitted[0] else 'NONE')]), fit_row_index=take,
        coefficient_issue_projection=np.array('float64 from canonical Decimal40 beta; certificate is exact exported beta'))
    assert all(value.dtype.kind != 'O' for value in result.values())
    return result

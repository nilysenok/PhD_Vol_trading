"""Artifact comparison only; never reads source or launches an optimizer."""
import numpy as np
from .train_source import NAMES


def compare(independent,primary,primary_predictions=None):
    own=independent['result'];other=primary['result'];cut=independent['cut']
    if cut!=primary['prefix']['cut'] or independent['past_digest']!=primary['prefix']['past_digest']:
        raise ValueError('TRAIN comparison source prefix mismatch')
    np.testing.assert_array_equal(independent['counts'],primary['prefix']['counts'])
    np.testing.assert_allclose(independent['location'],other['location'],atol=2e-15,rtol=2e-15)
    np.testing.assert_allclose(independent['pi'],primary['prefix']['pi'],atol=2e-15,rtol=2e-15)
    endpoints={}
    for label in ('diagonal','full'):
        a,b=own[label],other[label]
        if not a['passed'] or not b['passed'] or max(a['free_gradient_inf'],b['free_gradient_inf'])>1e-7:
            raise ValueError('TRAIN comparison nonconverged endpoint')
        endpoints[label]=dict(J_difference=float(a['J']-b['J']),own_free_gradient_inf=a['free_gradient_inf'],
                              primary_free_gradient_inf=b['free_gradient_inf'],
                              canonical_theta_max_abs=float(np.max(abs(np.asarray(a['theta'])-np.asarray(b['theta'])))))
    winner_match=own['selected']==other['selected']
    forecasts={};forecast_passed=False
    if primary_predictions is not None:
        if (primary_predictions['origin']!=cut or primary_predictions['last_state_day']!=cut-1
                or tuple(primary_predictions['names'])!=NAMES or tuple(primary_predictions['horizons'])!=(1,5,22)):
            raise ValueError('TRAIN comparison forecast clock/name/h identity')
        for label in ('D','J'):
            a=np.asarray(independent['cut_origin_predictions'][label]['forecast'])
            b=np.asarray(primary_predictions['forecast'][label])
            if a.shape!=(17,3) or b.shape!=a.shape or not np.isfinite(b).all() or (b<=0).any():
                raise ValueError('TRAIN comparison forecast schema')
            absolute=float(max(abs(a-b).ravel()));relative=float(max((abs(a-b)/abs(b)).ravel()))
            forecasts[label]=dict(max_absolute=absolute,max_relative=relative,passed=absolute<=1e-11 and relative<=1e-11)
        forecast_passed=all(item['passed'] for item in forecasts.values())
    return dict(passed=bool(winner_match and forecast_passed),scope='INDEPENDENT_FIRSTCUT_TRAIN_COMPARISON_ONLY',
                independent_training_performed=True,cut=cut,endpoints=endpoints,winner_match=winner_match,
                forecast_comparison_passed=forecast_passed,forecast=forecasts,full_all13_passed=False,
                quality_admission=False,source_reads_in_comparison=0)

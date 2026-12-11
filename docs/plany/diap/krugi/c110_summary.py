"""Pure fixed-view summary and preregistered primary gates, no market imports."""
import math
from c110_spec import CENTRES


def primary_screen(metrics, control):
    return dict(sharpe=metrics['sharpe_ew'] >= 1.5,
        years=all(math.isfinite(value) and value > 0 for value in metrics['years'].values()),
        measure=metrics['mera'] <= control['mera'],
        drawdown=metrics['prosadka_pct'] >= control['prosadka_pct'],
        without_best5=metrics['without_best5'] >= (.7 if metrics['strategy'] == 'S5' else 1.))


def fixed_result(manifests):
    return {item['name']: {name: view['metrics'] for name, view in item['views'].items()}
            for item in manifests}


def verify_summary(result, manifests):
    from c104_artifacts import canonical
    expected = fixed_result(manifests)
    if canonical(result) != canonical(expected):
        raise ValueError('Final result differs from saved complete view metrics')
    for name in CENTRES:
        metrics = expected[name]['primary']
        control = expected['control_'+name[:2]]['normalized_cut_fullraw']
        if metrics.get('strategy') != name[:2]:
            raise ValueError('Primary screen strategy differs from fixed centre')
        actual = metrics.get('primary_screen')
        calculated = primary_screen(metrics, control)
        if not isinstance(actual, dict) or set(actual) != set(calculated):
            raise ValueError('Incomplete primary screen evidence')
        if any(type(actual[key]) is not bool or actual[key] != value for key, value in calculated.items()):
            raise ValueError('Primary screen differs from saved monetary books')

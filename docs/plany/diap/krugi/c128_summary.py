"""Fixed C128 primary gates and exact fixed12/18 summary."""
import math
from c104_artifacts import canonical
from c128_spec import ALL_IDS, strategy_for, views_for, CENTRES, CONTROL_IDS, VIEWS


def primary_screen(metrics, control, strategy):
    return dict(sharpe=metrics['sharpe_ew'] >= 1.5,
        years=set(metrics['years']) == {str(y) for y in range(2015, 2022)}
            and all(math.isfinite(v) and v > 0 for v in metrics['years'].values()),
        measure=metrics['mera'] <= control['mera'],
        drawdown=metrics['prosadka_pct'] >= control['prosadka_pct'],
        without_best5=metrics['without_best5'] >= (.7 if strategy == 'S5' else 1.))


def fixed_result(manifests):
    return {item['name']: {name: view['metrics'] for name, view in item['views'].items()}
            for item in manifests}


def verify_summary(result, manifests):
    expected = fixed_result(manifests)
    if set(expected) != set(ALL_IDS) or canonical(result) != canonical(expected):
        raise ValueError('C128 final summary does not match fixed manifests')
    for name in CENTRES:
        metrics = expected[name]['primary']
        strategy = name.split(':')[1][:2]
        baseline = expected['C128:CTRL-'+strategy][VIEWS[-1]]
        screen = primary_screen(metrics, baseline, strategy)
        if metrics.get('primary_screen') != screen or any(type(v) is not bool for v in metrics['primary_screen'].values()):
            raise ValueError('C128 primary screen missing/different')

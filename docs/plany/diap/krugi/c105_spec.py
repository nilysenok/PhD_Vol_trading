"""Frozen C105 policy parameters; import never loads market data."""
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
CENTRES = dict(zip(NAMES, (.50, .90, 120, .10, .10, .50)))
NEIGHBOURS = dict(zip(NAMES, ((.40, .60), (.85, .95), (80, 160),
                            (.075, .125), (.075, .125), (.40, .60))))
CAP6 = frozenset(('S5-1', 'S5-3'))
GOALS = {
    'S5': dict(sharpe_ew=1.28, dohodnost_pct=1.8, ekspoziciya_pct=1.1,
        sdelok_vhodov_v_god=.74, prosadka_pct=-1.9, dolya_pribylnyh_dnej_pct=57.8),
    'S6': dict(sharpe_ew=2.06, dohodnost_pct=3.7, ekspoziciya_pct=3.1,
        sdelok_vhodov_v_god=2., prosadka_pct=-4.7, dolya_pribylnyh_dnej_pct=61.4)}


def parameter_for(name, parameter=None):
    if name not in NAMES:
        raise ValueError('Unknown C105 policy')
    value = CENTRES[name] if parameter is None else parameter
    if value not in (CENTRES[name], *NEIGHBOURS[name]):
        raise ValueError('Only preregistered centre/neighbours permitted')
    return value

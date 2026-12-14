"""C124 finite experiment and saved columns."""
from c112_spec import VIEWS

CENTRES = tuple(f'C124:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C124:CTRL-S5','C124:CTRL-S6')
DIAGNOSTICS = tuple(f'C124:{k}-S{s}' for k in ('REF118','EARLY','NOPEER','NEUTRAL','UNCOND') for s in (5,6))
ALL_IDS = CONTROL_IDS+DIAGNOSTICS+CENTRES
R_YEARS = tuple(range(2015,2022))
DECISIONS = 'ticker decision_time route selected reason'.split()
ORDERS = 'ticker decision_time route status bar'.split()
LEDGER = 'ticker decision_time route bar timestamp x fee price reason'.split()
PROBES = 'ticker timestamp kind reason witness'.split()


def strategy_for(name):
    if name not in ALL_IDS:
        raise ValueError('Unknown C124 callback')
    return name[5:7] if name in CENTRES else name[-2:]


def views_for(name):
    if name in CONTROL_IDS:
        return set(VIEWS)
    return {'primary'}

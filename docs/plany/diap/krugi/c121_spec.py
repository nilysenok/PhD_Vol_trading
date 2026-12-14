"""C121 finite experiment and saved columns."""
from c112_spec import VIEWS

CENTRES = tuple(f'C121:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C121:CTRL-S5','C121:CTRL-S6')
DIAGNOSTICS = tuple(f'C121:{k}-S{s}' for k in ('B0','ROLL') for s in (5,6))
ALL_IDS = CONTROL_IDS+DIAGNOSTICS+CENTRES
R_YEARS = tuple(range(2015,2022))
DECISIONS = 'ticker source_id bar decision_time reason selected'.split()
ACTIONS = 'ticker source_id timestamp action'.split()
MODES = 'timestamp mode active below above'.split()
LEDGER = 'ticker source_id bar timestamp old_x x fee price reason'.split()


def strategy_for(name):
    if name not in ALL_IDS:
        raise ValueError('Unknown C121 callback')
    return name[5:7] if name in CENTRES else name[-2:]


def views_for(name):
    if name in CONTROL_IDS:
        return set(VIEWS)
    return {'primary','half'} if name.startswith('C121:B0-') else {'primary'}

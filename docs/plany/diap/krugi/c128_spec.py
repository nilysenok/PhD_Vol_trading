"""C128 finite experiment and saved columns."""
from c112_spec import VIEWS

CENTRES = ('C128:S5-1','C128:S5-2','C128:S6-1')
CONTROL_IDS = ('C128:CTRL-S5','C128:CTRL-S6')
DIAGNOSTICS = tuple('C128:'+k for k in (
    'REF118-S5','REF118-S6','LOSS-S5','REVERSE-S5','NEUTRAL-S5','ALL-S6','BROAD-S6'))
PAIRS = ('C128:S5-2','C128:REVERSE-S5','C128:NEUTRAL-S5')
ALL_IDS = CONTROL_IDS+DIAGNOSTICS+CENTRES
R_YEARS = tuple(range(2015,2022))


def strategy_for(name):
    if name not in ALL_IDS:
        raise ValueError('Unknown C128 callback')
    return name[5:7] if name in CENTRES else name[-2:]


def views_for(name):
    if name in CONTROL_IDS:
        return set(VIEWS)
    return {'primary'}

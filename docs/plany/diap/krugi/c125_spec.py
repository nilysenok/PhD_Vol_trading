"""C125 finite experiment and saved columns."""
from c112_spec import VIEWS

CENTRES = tuple(f'C125:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C125:CTRL-S5','C125:CTRL-S6')
DIAGNOSTICS = tuple(f'C125:{k}-S{s}' for k in ('REF118','RECLAIM','GAPUP','OPENFLOW') for s in (5,6))
ALL_IDS = CONTROL_IDS+DIAGNOSTICS+CENTRES
R_YEARS = tuple(range(2015,2022))


def strategy_for(name):
    if name not in ALL_IDS:
        raise ValueError('Unknown C125 callback')
    return name[5:7] if name in CENTRES else name[-2:]


def views_for(name):
    if name in CONTROL_IDS:
        return set(VIEWS)
    return {'primary'}

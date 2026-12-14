"""C130 finite experiment and saved columns."""
from c112_spec import VIEWS

CENTRES = ('C130:S5-1','C130:S6-1','C130:S6-2')
CONTROL_IDS = ('C130:CTRL-S5','C130:CTRL-S6')
DIAGNOSTICS = tuple('C130:'+k for k in (
    'REF118-S5','REF118-S6','HOME-S5','PRICE-S5','SIZE-S5','TOTAL-S5',
    'UP-S6','ORDER-S6','BIG-S6','COUNT-S6','DISCOUNT-S6','MAJ-S6'))
ALL_IDS = CONTROL_IDS+DIAGNOSTICS+CENTRES
R_YEARS = tuple(range(2015,2022))


def strategy_for(name):
    if name not in ALL_IDS:
        raise ValueError('Unknown C130 callback')
    return name[5:7] if name in CENTRES else name[-2:]


def views_for(name):
    if name in CONTROL_IDS:
        return set(VIEWS)
    return {'primary'}

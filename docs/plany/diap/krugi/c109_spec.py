"""Frozen C109 constants, with no input loading or empirical selection."""
from c107_spec import EDGES, DELTA

NAMES = tuple(f'S{s}-{m}' for s in (5, 6) for m in (1, 2, 3))
R_YEARS = tuple(range(2015, 2022))
STAGES, MIN_LEAF, MIN_TRAIN = 32, 100, 1000
GROUPS = (('AFLT', 'IRAO', 'MGNT', 'MTSS', 'PHOR', 'TATN'),
          ('ALRS', 'LKOH', 'MOEX', 'NVTK', 'RTKM', 'VTBR'),
          ('HYDR', 'LSRG', 'MTLR', 'OGKB', 'SBER'))
CENTRES = {name: 730 if name.endswith('-1') else 0 if name.endswith('-2') else 150000
           for name in NAMES}
NEIGHBOURS = {1: (365, 1460), 2: (-250000, 250000), 3: (125000, 175000)}


def parameter_for(name, value=None):
    if name not in NAMES:
        raise ValueError('Unknown C109 centre')
    parameter = CENTRES[name] if value is None else value
    if isinstance(parameter, bool) or parameter not in (CENTRES[name], *NEIGHBOURS[int(name[-1])]):
        raise ValueError('Unregistered C109 parameter')
    return int(parameter)


def group_for(ticker):
    found = [i for i, group in enumerate(GROUPS) if ticker in group]
    if len(found) != 1:
        raise ValueError('Primary ticker lacks its unique fixed C109 group')
    return found[0]

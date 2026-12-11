"""Frozen C107 specification. Import performs no market/fit operations."""
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
CENTRES = dict(zip(NAMES, (3, .65, 3, 3, .65, 3)))
NEIGHBOURS = dict(zip(NAMES, ((2, 4), (.60, .70), (2, 4), (2, 4), (.60, .70), (2, 4))))
STAGES, MIN_LEAF, MIN_TRAIN = 32, 100, 1000
CLASS_MIN = 200
R_YEARS = tuple(range(2015, 2022))
DELTA = 1e-8
ENTRY_MARGIN = 150000
EDGES = tuple((0., .25, .5, 1., 2., 4., 8.) if f == 3 else
              (-.75, -.5, -.25, 0., .25, .5, .75) if f == 4 else
              (-2., -1., -.5, 0., .5, 1., 2.) for f in range(8))


def parameter_for(name, value=None):
    if name not in NAMES:
        raise ValueError('Unknown C107 centre')
    result = CENTRES[name] if value is None else value
    if result not in (CENTRES[name], *NEIGHBOURS[name]):
        raise ValueError('Unregistered C107 parameter')
    return result

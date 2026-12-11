"""Frozen C108 RETURN, current-capital-price and KEEP/EXIT specification."""
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
CENTRES = {name: 0 if name.endswith('-3') else 150000 for name in NAMES}
NEIGHBOURS = {name: (-25000, 25000) if name.endswith('-3') else
              (125000, 175000) for name in NAMES}
STAGES, MIN_LEAF, MIN_TRAIN = 32, 100, 1000
R_YEARS = tuple(range(2015, 2022))
DELTA, D_DELTA, ENTRY_MARGIN = 1e-8, 1e-6, 150000
EDGES = tuple((0., .25, .5, 1., 2., 4., 8.) if f == 3 else
              (-.75, -.5, -.25, 0., .25, .5, .75) if f == 4 else
              (-2., -1., -.5, 0., .5, 1., 2.) for f in range(8))
M1_EDGES = EDGES + ((0., .005, .01, .02, .04, .08, .16),
                   (0., .0125, .025, .05, .1, .2, .4))
CONT_EDGES = EDGES + ((0., .25, .5, 1., 1.5, 2., 2.5),)*2 + (
    (0., .25, .5, 1., 2., 3., 4.), (0., .125, .25, .5, 1., 2., 4.))


def parameter_for(name, value=None):
    if name not in NAMES:
        raise ValueError('Unknown C108 centre')
    result = CENTRES[name] if value is None else value
    if result not in (CENTRES[name], *NEIGHBOURS[name]):
        raise ValueError('Unregistered C108 parameter')
    return result


def heads(name, ablation=False):
    if name.endswith('-1'):
        return ('exc',) if ablation else ('scaled',)
    return ('nominal', 'duration') if name.endswith('-2') else ('fresh', 'continuation')


def policy(name):
    return 'RECOVERY' if name.endswith('-1') else 'ACCEPT'

"""Frozen C104 centres and pure lazy dispatch. Import performs no I/O."""
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
CENTRES = dict(zip(NAMES, (.10, 3, 2, .25, .50, .10)))
NEIGHBOURS = dict(zip(NAMES, ((.075, .125), (2, 4), (1, 3),
                            (.20, .30), (.40, .60), (.075, .125))))
MODES = dict(zip(NAMES, ('barrier', 'pnf', 'swing', 'barrier', 'vwap', 'divergence')))
EVENT_COLUMNS = ['signal_bar', 'signal_time', 'eligible', 'reason', 'name',
                 'parameter', 'mode', 'target', 'lower', 'cap']
AUX_KEYS = ('events', 'diagnostics', 'extrema', 'patterns', 'pnf', 'buckets')


def generate(raw, name, parameter=None, context=None):
    """One ticker, already corporate-normalized raw bars; no file reading."""
    if name not in NAMES:
        raise ValueError(f'Unknown C104 centre {name}')
    parameter = CENTRES[name] if parameter is None else parameter
    if parameter not in (CENTRES[name], *NEIGHBOURS[name]):
        raise ValueError('Only preregistered centre/neighbours are permitted')
    if name.startswith('S5'):
        from c104_events_s5 import generate as implementation
    else:
        from c104_events_s6 import generate as implementation
    return implementation(raw, name, parameter, context)

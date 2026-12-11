"""Frozen C106 definitions and lazy pure dispatch. No I/O or market loader."""
NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
SOURCE_NAMES = ('S5-1', 'S5-2', 'S6-1', 'S6-2')
CENTRES = {name: 1. if name.endswith('3') else 2 for name in NAMES}
NEIGHBOURS = {name: (.5, 2.) if name.endswith('3') else (1, 3) for name in NAMES}
from c105_spec import GOALS  # unchanged goal constants only, no execution/models


def generate(raw, name, parameter=None, context=None, ticker='T'):
    if name not in SOURCE_NAMES:
        raise ValueError('Only four immutable source rules have generate streams')
    value = CENTRES[name] if parameter is None else parameter
    if value not in (CENTRES[name], *NEIGHBOURS[name]):
        raise ValueError('Unregistered C106 parameter')
    from c106_inputs import context_for
    from c106_patterns import generate_pattern
    from c106_contacts import generate_contacts
    ctx = context_for(raw, context, ticker)
    function = generate_pattern if name.endswith('1') else generate_contacts
    return function(ctx, name, int(value))

"""Prospective C112 deterministic policies; no data or model entrypoints."""
import pandas as pd
from c110_spec import SOURCE_FIELDS

CENTRES = tuple(f'C112:S{s}-{m}' for s in (5, 6) for m in (1, 2, 3))
CONTROL_IDS = ('C112:CTRL-S5', 'C112:CTRL-S6')
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw')
R_YEARS = tuple(range(2015, 2022))


def specification(name, variant=None):
    base, *suffix = name.split(':')[1:] if name.startswith('C112:') else []
    if 'C112:'+base not in CENTRES or len(suffix) > 1:
        raise ValueError('Unknown C112 policy')
    if suffix:
        if variant is not None and variant != suffix[0]:
            raise ValueError('Contradictory C112 variant')
        variant = suffix[0]
    mechanism = int(base[-1])
    allowed = {1: (None, 'BODY_ONLY', 'CLV_ONLY'), 2: (None, 'K0', 'K2'),
               3: (None, 'R0', 'R2')}[mechanism]
    if variant not in allowed:
        raise ValueError('Unknown fixed C112 neighbor')
    return dict(policy_id='C112:'+base+(':'+variant if variant else ''),
        strategy=base[:2], mechanism=mechanism, mode=('SHAPE', 'FULLBAR', 'RETEST')[mechanism-1],
        variant='CENTRE' if variant is None else variant,
        k=0 if variant == 'K0' else 2 if variant == 'K2' else 1,
        r=0 if variant == 'R0' else 2 if variant == 'R2' else 1)


def deadline(entry, strategy):
    day = pd.Timestamp(entry).normalize()
    primary = day+pd.offsets.BDay(1)+pd.Timedelta(minutes=630 if strategy == 'S5' else 610)
    hard = day+pd.offsets.BDay(6)+pd.Timedelta(hours=10)
    return min(primary, hard)


def window(start, strategy):
    stamp = pd.Timestamp(start)
    minute = stamp.hour*60+stamp.minute
    return stamp.weekday() < 5 and 660 <= minute < (1070 if strategy == 'S5' else 1020)

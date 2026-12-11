"""Frozen C110 centres and clocks. Import has no market I/O."""
import pandas as pd

CENTRES = tuple(f'S{s}-{m}' for s in (5, 6) for m in (1, 2, 3))
CONTROL_IDS = ('control_S5', 'control_S6')
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw')
EDGES = ((-2., -1., -.5, 0., .5, 1., 2.), (0., 1., 2., 3., 4., 6., 8.),
         (-2., -1., -.5, 0., .5, 1., 2.), (-2., -1., -.5, 0., .5, 1., 2.))
MIN_TRAIN, MIN_LEAF, STAGES = 1000, 100, 32
ROOT_TOKEN = 'C110_ROOT_GO'
SOURCE_FIELDS = ('vremya', 'open', 'high', 'low', 'close', 'volume', 'div', 'zapret_div')


def centre(name):
    if name not in CENTRES:
        raise ValueError('Unknown fixed C110 centre')
    number = int(name[-1])
    return dict(name=name, strategy=name[:2], mechanism=number,
                utility_threshold=0, shrinkage=100, volume_fraction=.10)


def deadline(entry_time, strategy, mechanism=0):
    day = pd.Timestamp(entry_time).normalize()+pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day += pd.Timedelta(days=1)
    minutes = 1080 if mechanism == 3 else (630 if strategy == 'S5' else 610)
    return day+pd.Timedelta(minutes=minutes)


def source_id(strategy, ticker, signal_time):
    return f'B0|{strategy}|{ticker}|{pd.Timestamp(signal_time).isoformat()}'


def generate(context, strategy):
    from c110_source import generate as implementation
    return implementation(context, strategy)

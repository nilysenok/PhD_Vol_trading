"""Frozen KGE/path consumers: invented future perturbation and civil projection."""
import argparse
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import options_kge841 as k
from models_v2.gl3v.gibrid.a1_native840 import NAMES


def check():
    rng = np.random.default_rng(1841)
    days = np.arange(np.datetime64('2014-06-01'), np.datetime64('2015-03-01'))
    frame = pd.DataFrame({'date': np.tile(pd.to_datetime(days), 17),
        'ticker': np.repeat(NAMES, len(days)), 'rv': rng.uniform(.1, 2., 17*len(days))})
    axis = np.arange(np.datetime64('2014-12-01'), np.datetime64('2015-01-01'))
    changed = frame.copy()
    changed.loc[changed.date >= pd.Timestamp('2015-01-01'), 'rv'] *= 1e5
    first, codes, ok = k.raw(frame, NAMES, axis)
    again, codes2, ok2 = k.raw(changed, NAMES, axis)
    for a, b in ((first, again), (codes, codes2), (ok, ok2)):
        np.testing.assert_array_equal(a, b)
    p, reasons = k.paths(frame, NAMES, axis)
    p2, reasons2 = k.paths(changed, NAMES, axis)
    np.testing.assert_array_equal(p, p2); np.testing.assert_array_equal(reasons, reasons2)
    subset = axis[[1, 6, 9, 20]]
    a, b, c = k.raw(frame, NAMES, subset)
    for full, part in ((first, a), (codes, b), (ok, c)):
        np.testing.assert_array_equal(full[axis.searchsorted(subset)], part)
    # RV at the SAME issue date is also excluded, independently of civil day.
    current = frame.copy(); current.loc[current.date == pd.Timestamp('2014-12-20'), 'rv'] *= 1e5
    a, b, c = k.raw(current, NAMES, np.array(['2014-12-20'], dtype='datetime64[D]'))
    at = axis.searchsorted(np.datetime64('2014-12-20'))
    for full, part in ((first, a), (codes, b), (ok, c)):
        np.testing.assert_array_equal(full[at:at+1], part)
    print('PASS 841 invented KGE/path future/current exclusion and native/civil projection; actual readers 0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args(); check()

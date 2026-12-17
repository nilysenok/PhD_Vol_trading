"""Released DEV quality loader; imports/readers only after QUALITY grant."""
import numpy as np
from .a1_input840 import ROOT
from .a1_native840 import NATIVE
from .a1_quality_math840 import RULES


def load(key, reference, head_record):
    tag, block, h_text = key.split('_'); h = int(h_text)
    with np.load(ROOT/reference['legacy']['path'], allow_pickle=False) as old:
        names, s, y = old['names'].copy(), old['s'].copy(), old['y'].copy()
        base = {r: old[r].copy() for r in ('B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R')}
    with np.load(NATIVE/(key+'.npz'), allow_pickle=False) as native:
        if int(native['h']) != h or str(native['tag']) != tag or str(native['block']) != block:
            raise ValueError('A1_QUALITY_LABEL_H_BRANCH_CONTRACT')
        np.testing.assert_array_equal(native['s'], s)
        np.testing.assert_array_equal(native['names'], names)
        np.testing.assert_array_equal(native['Y'], y)
        positive = y > 0
        if not ((s[:, None] < native['v'])[positive].all() and (native['v'] <= native['end'])[positive].all()):
            raise ValueError('A1_QUALITY_LABEL_MATURITY_OR_BLOCK_PURGE')
        np.testing.assert_array_equal(native['L_J'], base['L_J'])
    old_forecasts = {}
    for number in ('835', '837', '838', '839'):
        with np.load(ROOT/reference[number]['path'], allow_pickle=False) as data:
            np.testing.assert_array_equal(data['query_s'], s)
            np.testing.assert_array_equal(data['query_LJ'], base['L_J'])
            np.testing.assert_array_equal(data['names'], names)
            if 'h' in data.files and int(data['h']) != h:
                raise ValueError('A1_QUALITY_REFERENCE_HORIZON')
            if number == '835' and str(data['target_anchor']) != f'L_J_h{h}':
                raise ValueError('A1_QUALITY_835_NATIVE_ANCHOR')
            old_forecasts[number] = data['forecasts'].copy()
    np.testing.assert_array_equal(old_forecasts['839'][0], old_forecasts['838'][2])
    base.update(F835=old_forecasts['835'][1], V837=old_forecasts['837'][2],
                N838=old_forecasts['838'][0], A838=old_forecasts['838'][1], K838=old_forecasts['838'][3],
                V838=old_forecasts['838'][2], I839=old_forecasts['839'][1],
                K839=old_forecasts['839'][3], S839=old_forecasts['839'][2])
    with np.load(ROOT/'early_840_A1'/head_record['file'], allow_pickle=False) as current:
        if int(current['h']) != h or str(current['tag']) != tag or str(current['block']) != block:
            raise ValueError('A1_QUALITY_CANDIDATE_HORIZON')
        np.testing.assert_array_equal(current['s'], s)
        np.testing.assert_array_equal(current['names'], names)
        np.testing.assert_array_equal(current['query_LJ'], base['L_J'])
        np.testing.assert_array_equal(current['rules'], ['C840', 'H840', 'S840', 'K840'])
        for name, value in zip(('C840', 'H840', 'S840', 'K840'), current['forecasts']):
            base[name] = value.copy()
    if tuple(base) != RULES:
        raise ValueError('A1_QUALITY_EXACT20_ORDER')
    return names, s, y, base

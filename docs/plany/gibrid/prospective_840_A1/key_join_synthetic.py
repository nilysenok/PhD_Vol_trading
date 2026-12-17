"""Synthetic exact numeric-reader/key-proof join; no actual source IO."""
from hashlib import sha256
import pandas as pd
from models_v2.gl3v.gibrid.a1_native840 import compare_frame_keys, NAMES


def run():
    frame = pd.DataFrame([(pd.Timestamp('2014-01-02'), n) for n in NAMES], columns=['date', 'ticker'])
    raw = ''.join('2014-01-02,'+n+'\n' for n in sorted(NAMES)).encode()
    permit = dict(keys_prefixes={'full': dict(rows=17, keys_sha256=sha256(raw).hexdigest())})
    compare_frame_keys(frame, 'full', permit)
    for wrong in (frame.iloc[1:].copy(), pd.concat([frame, frame.iloc[:1]], ignore_index=True)):
        try:
            compare_frame_keys(wrong, 'full', permit)
        except ValueError:
            pass
        else:
            raise AssertionError('MISSING_OR_DUPLICATE_KEY_MUST_STOP')
    print('PASS: synthetic completekeyjoin/missing/duplicate; actualprojections0')


if __name__ == '__main__':
    run()

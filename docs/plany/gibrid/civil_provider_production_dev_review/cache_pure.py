"""Exact-byte/access-count proof for checker-only NPZ caching, invented bytes."""
from io import BytesIO
from collections import Counter
import numpy as np
from .actual_cache import CachedArrays


def main():
    arrays=dict(bank16_z=np.arange(128*16,dtype=np.float64).reshape(128,16),
        bank19_z=np.arange(128*19,dtype=np.float64).reshape(128,19),
        names=np.array(['PURE_A','PURE_B']),dates=np.array(['2015-01-01','NaT'],dtype='datetime64[D]'),
        exceptional=np.array([0.,-0.,np.nan,np.inf]))
    stream=BytesIO();np.savez_compressed(stream,**arrays);stream.seek(0)
    with np.load(stream,allow_pickle=False) as archive:
        class Counted:
            files=archive.files
            calls=Counter()
            def __getitem__(self,key):self.calls[key]+=1;return archive[key]
        source=Counted();cached=CachedArrays(source)
        assert cached.files==archive.files
        for key in archive.files:
            expected=archive[key]
            for _ in range(120):
                got=cached[key]
                assert got.dtype==expected.dtype and got.shape==expected.shape and got.tobytes()==expected.tobytes()
            assert source.calls[key]==1
        try:cached['UNKNOWN']
        except KeyError:pass
        else:raise AssertionError('missing key accepted')
        assert 'UNKNOWN' not in cached.cache
        assert sum(source.calls[k] for k in archive.files)==len(archive.files)
    print('PASS checker cache:600requested reads→5decodes, dtype/shape/bytes exact, missingkeyunchanged; historical0')


if __name__=='__main__':main()

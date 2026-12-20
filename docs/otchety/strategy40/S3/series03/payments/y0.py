"""Confirmed-event omission, diagnostics only, no search metrics."""
import sys
from ybase import extra,run,main,configured,archive,np


def prepare(n,f,clean):
    assert n==0
    states = extra.signals(clean,76)
    for k in 'ABC':
        with archive(76,k) as z:
            np.testing.assert_array_equal(states[k],z['state'])
    return configured(clean,{k+'2':(states[k+'2'],clean['right']) for k in 'ABC'})


def calc(folder,emit,n):
    return run(folder,emit,n,prepare)


if __name__=='__main__':
    main(0,sys.argv[1],calc)

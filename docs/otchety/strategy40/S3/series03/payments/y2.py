"""Partial reallocation with actual cash correctly distinct from information at the decision."""
import sys
from ybase import configured,run,main,components,demand,np
from yscore import previous,score
from ycheck import MAP


def identify(n,k):
    prev = MAP[n][k]
    return int(prev[:-1]),prev[-1]


def prepare(n,f,clean):
    assert n in (2,3)
    target = clean['k']&clean['right']
    models = {}
    for k in MAP[n]:
        number,key = identify(n,k)
        for mod in components(number):
            np.testing.assert_array_equal(mod.plan(clean)[key],target)
        models[k] = target,clean['right']
    return configured(clean,models)


def weight(n,k,clean,lag):
    number,key = identify(n,k)
    paths = []
    for mod in components(number):
        params = dict(clean)
        if hasattr(mod,'features'):
            params.update(mod.features(params))
        target = mod.plan(params)[key]
        np.testing.assert_array_equal(target,clean['k']&clean['right'])
        paths.append(mod.execute(params,key,lag,target))
    (x,v),(y,w) = paths
    for field in ('orders','fills','held'):
        np.testing.assert_array_equal(x[field],y[field])
    np.testing.assert_array_equal(v,w)
    np.testing.assert_array_equal(x['fills'].cumsum(0),v>0)
    demand(not ((v>0)&~x['held']).any() and not ((x['fills']>0)&~clean['right']).any(),'authority')
    demand(v.min()>=0 and v.max()<=1 and not v[:144*9].any() and
           (v>0).sum(1).max()<=3,'weight')
    return x,v


def calc(folder,emit,n):
    return run(folder,emit,n,prepare,previous,score,weight)


if __name__=='__main__':
    main(2,sys.argv[1],calc)

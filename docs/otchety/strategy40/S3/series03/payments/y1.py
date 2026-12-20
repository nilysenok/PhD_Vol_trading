"""Historical episode ranking on confirmed amounts. Old X1 is independently replayed at K0."""
import sys
from ybase import configured,run,main,archive,np
from yscore import previous,score
import author70,peer70,choice108


def original(g,rights):
    args = g['o'],g['k'],rights,g['month'],1,1,True
    a,b = [m.execute(*args) for m in (author70,peer70)]
    for f in ('orders','fills','held'):
        np.testing.assert_array_equal(a[f],b[f])
    return a


def prepare(n,f,clean):
    assert n==1
    rights,scores = choice108.ranks(108,f,clean)
    for k in 'ABC':
        with archive(108,k+'1') as old:
            replay = original(clean,old['rights'].repeat(9,0))
            for field in ('orders','fills','held'):
                np.testing.assert_array_equal(replay[field],old['main_'+field])
        with archive(108,k+'2') as old:
            np.testing.assert_array_equal(rights[k+'2'],old['rights'])
    models = {k:(clean['k'],v.repeat(9,0)) for k,v in rights.items() if not k.endswith('0')}
    return configured(clean,models,{k:dict(ranking=scores[i]) for i,k in enumerate('ABC')})


def calc(folder,emit,n):
    return run(folder,emit,n,prepare,previous,score)


if __name__=='__main__':
    main(1,sys.argv[1],calc)

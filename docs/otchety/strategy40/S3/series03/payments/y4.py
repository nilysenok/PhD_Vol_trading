"""Only two fresh candidates, the two distinct A rules, with the original paired controls."""
import sys
from ybase import configured,run,main,archive,np,read
from yscore import previous,score
from ycheck import MAP
from payfields173 import difference
import s3rating


def prepare(n,f,clean):
    assert n==4
    expected = read()
    models,notes = {},{}
    for number in (138,139):
        rights,score,t = s3rating.rank(number,f,clean)
        for key in rights:
            source = str(number)+key
            actual = rights[key].repeat(9,0)
            ranked = score[key][t]
            with archive(number,key) as original:
                diff = expected[source]['main']['indicators']
                assert difference(ranked,original['ranking'])==diff['ranking']
                assert difference(actual,original['rights'])==diff['rights']
                np.testing.assert_array_equal(t,original['decisions'])
            for k,old in MAP[4].items():
                if old==source:
                    models[k] = clean['k'],actual
                    notes[k] = dict(ranking=ranked,decisions=t)
        if number==139:
            notes['B'].update(same_local_rights=np.array_equal(rights['A'],rights['H']))
    assert set(models)==set(MAP[4])
    result = configured(clean,models,notes)
    assert 'C' not in result[0]
    return result


def calc(folder,emit,n):
    return run(folder,emit,n,prepare,previous,score)


if __name__=='__main__':
    main(4,sys.argv[1],calc)

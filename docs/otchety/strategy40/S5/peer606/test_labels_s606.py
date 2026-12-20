from itertools import product
import pytest

from peer606.labels import translate, preserved
from peer606.universe import PRIMARY, EXTRA, PART


def fake():
    pairs=[dict(a=a,b=b,part=r,pass_X='PASS',pass_K='REJECT',delta_X='0.1')
           for (a,b),r in product(PRIMARY,PART)]
    pairs.extend(dict(a=a,b=b,part=r,pass_X='',pass_K='',delta_X='0')
                 for (a,b),r in product(EXTRA,PART))
    return {'pairs':pairs,'support':[{'status':'PASS'}]}


def test_only_two_fields():
    t = fake()
    new, counts = translate(t)
    assert (counts['pass_K_REJECT'],counts['pass_X_PASS'],counts['pass_X_absent'])==(62,62,24)
    assert new['pairs'][-1]==t['pairs'][-1]
    assert new['pairs'][0]['pass_K']=='False'
    assert t==fake()


@pytest.mark.parametrize('bad',['','False','True',' PASS','0','INSUFFICIENT','REJECT '])
def test_bad_token(bad):
    t=fake()
    t['pairs'][61]['pass_X']=bad
    with pytest.raises(ValueError):
        translate(t)


@pytest.mark.parametrize('bad',['PASS','REJECT','True','null'])
def test_nonempty_aux(bad):
    t=fake()
    t['pairs'][62]['pass_K']=bad
    with pytest.raises(ValueError):
        translate(t)


@pytest.mark.parametrize('bad',['changed','primary','copy','duplicate','less','order'])
def test_no_other_changes(bad):
    t=fake()
    new,_=translate(t)
    if bad=='changed':
        new['pairs'][0]['delta_X']='0.1000'
    if bad=='primary':
        new['pairs'][0]['pass_K']='True'
    if bad=='copy':
        new['support']=[]
    if bad=='duplicate':
        new['pairs'][1]=new['pairs'][0]
    if bad=='less':
        new['pairs'].pop()
    if bad=='order':
        new['pairs'].reverse()
    with pytest.raises(ValueError):
        preserved(t,new)

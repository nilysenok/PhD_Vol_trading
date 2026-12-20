import pytest
from peer607 import peer607_conditions as c

TICKERS=tuple(chr(65+n) for n in range(17))


def record(axis,key,w):
    r=dict(weight=str(w),cells=str(w),omission=key,part='R2',axis=axis,stable='True' if w else '')
    for s in c.SIDES:
        for k in c.USAGE:
            r[s+'_'+k]=r['raw_'+s+'_'+k]=str(w)
    for k in c.KINDS:
        r.update({k:'10000' if w else '',k+'_left':str(w),k+'_right':'0',k+'_sign':'1' if w else '',
                  k+'_m1':'10000' if w else '',k+'_m2':'0' if w else '',k+'_upper':'10000' if w else '',
                  k+'_positive_mass':str(w)})
    return r


def build():
    w={'all':1,**{t:int(t!='A') for t in TICKERS},'2019':0,'2020':0,'2021':1}
    return {axis:{key:record(axis,key,n) for key,n in w.items()} for axis in ('net','move')}


def test_mixed():
    results=c.axes('R2',{('A',1):1},TICKERS,build())
    for items,slack in results.values():
        assert slack==1
        assert items['all'][1:] == (False,(1,1,1))
        assert items['A'][1:] == (False,())


@pytest.mark.parametrize('key,field,value',[('B','stable','False'),('C','original_positive_mass','0'),('F','exact_upper','9999'),('C','original','9999.9999'),
                         ('2019','exact_m2','0'),('2020','stable','False'),('D','right_buys','0'),
                         ('E','cells','0'),('A','original_positive_mass','1'),('F','exact_m1','2')])
def test_counterfeit(key,field,value):
    t=build()
    t['move'][key][field]=value
    with pytest.raises(AssertionError):
        c.axes('R2',{('A',1):1},TICKERS,t)

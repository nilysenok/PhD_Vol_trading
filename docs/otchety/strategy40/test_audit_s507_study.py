from copy import deepcopy
import pytest
import audit_s507_study as a


def sample():
    signs=dict(support={'-00':1,'absent':79},complete={'000':80},exclusions={'+++':1640})
    checks=dict(signs=signs,chain='f'*64,sides=2,maximum=1e-14)
    graph=[]
    for i,x in enumerate(a.BOOKS[1:]):
        for j,y in enumerate(a.BOOKS[1:]):
            if x!=y and x.startswith('E_')==y.startswith('E_'):
                signed=[str(j-i)]*4
                graph.append(dict(a=x,b=y,author=signed,independent=signed,
                             signs=[1 if j>i else -1]*4,edge=j>i))
    return dict(graph=graph,checks=[checks,deepcopy(checks)],signs=signs,
                maximum=dict.fromkeys(a.FILES,0.))


@pytest.mark.parametrize('bad', ['', 'delta','edge','zero','coverage','axis','order','levels','chain',
                                'counts','sign','missing'])
def test_whole(bad):
    d=sample()
    row=d['graph'][0]
    if bad=='delta':
        d['maximum']['trades']=2.1e-12
    if bad=='edge':
        row['edge']=not row['edge']
    if bad=='zero':
        row['independent']=['0']*4
    if bad=='coverage':
        d['graph'][-2]=row
    if bad=='axis':
        row['signs'].pop()
    if bad=='order':
        row['independent']=['100']*4
    if bad=='levels':
        for c in d['checks']:
            c['sides']=0
    if bad=='chain':
        d['checks'][1]['chain']='e'*64
    if bad in ('counts','sign'):
        for c in d['checks']:
            c['signs']['exclusions']={'+++':1639} if bad=='counts' else {'+na':1640}
    if bad=='missing':
        d['maximum'].pop('ticker_year')
    if not bad:
        assert len(a.STEPS)==28 and len(a.FILES)==41 and a.decisions(d)==144
    else:
        with pytest.raises(ValueError):
            a.decisions(d)

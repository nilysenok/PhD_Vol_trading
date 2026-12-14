import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_stats_check as s


@pytest.mark.parametrize('bits',[4,7])
def test_extremes(bits):
    rows = {k:s.describe(v+[0.]*17) for k,v in {
        'p':[1.]*7,'q':[1.]*7,'n':[-1.]*7,'z':[0.]*7,'a':[1.]+[0.]*6}.items()}
    report = s.grid(rows,bits)
    r = report['rows']
    assert r['n']['n']==r['z']['n']==1<<bits
    assert r['p']['n']==r['q']['n']==1 and r['a']['n']==1<<(bits-1)
    assert 'q' not in report['winners'] and r['p']['nmax']==2
    assert s.score(r['a'],1)<0 and s.score(r['z'],0)==0
    assert r['z']['changed']==[] and r['z']['zeros_grid']==bits


def test_round():
    # 10^12 / 8192 has fractional part .5
    x = s.describe([1/8192,-1/8192,3/8192,-3/8192,1e-14,0.,0.]+[0.]*17)
    assert x['q'][:5]==[122070312,-122070312,366210938,-366210938,0]
    assert s.grid({'x':x},7)['rows']['x']['changed']==[4]
    assert s.axis([0.,0.])['neff'] is None
    assert s.axis([2.,-1.])['flip']==[0]
    assert s.axis([2.,-2.])['neff']==2
    z = s.describe([0.]*24)
    def out(a):
        return dict(rows={'x':a},grids={'B7':s.grid({'x':a},7)})
    c = s.compare(out(z),out(x))
    assert c['q']==c['sign']==c['grids']['B7']['rows']==['x']


def test_bad(tmp_path):
    z = dict(years=dict.fromkeys(s.YEARS,0.),tickers=dict.fromkeys(s.PAPERS,0.))
    assert s.extract(z)==[0.]*24
    for v in [True,None,1.,float('inf')]:
        z['years']['2015'] = v
        with pytest.raises(ValueError):
            s.extract(z)
    p = tmp_path.resolve()/'s'
    p.write_text('{"k":0,"k":1}')
    for h in ['bad',s.sha(p.read_bytes())]:
        with pytest.raises(ValueError):
            s.read(p,h)

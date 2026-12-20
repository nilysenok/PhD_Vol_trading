"""No saved fixtures. Exemplar rows and a new scratch directory per test."""
import pytest
from narrative07 import runner as r


def record():
    return [dict(event='START',calls=0,mode='R',num='01',pin='r',code={},method=r.TABLES,inputs=None),
            dict(event='PRINT',case='R',calls=0,original='h',written=1,charged=4096,sha={'x':'y'}),
            dict(event='SUCCESS',calls=0,cases=1)]


@pytest.mark.parametrize('i,key,x',[(0,'method','bad'),(0,'num','02'),(0,'mode','fixtures'),
                                    (0,'pin','BAD'),(0,'inputs',{}),(0,'calls',True),(1,'case','a'),
                                    (1,'original','z'),(1,'written',0),(1,'charged',0),(1,'charged',2**22),
                                    (2,'cases',2),(2,'event','ERROR'),(2,'calls',1)])
def test_bad(i,key,x):
    rows=record()
    assert r.printed(rows,{},'r',dict(sha='h'))==rows[1]
    rows[i][key]=x
    with pytest.raises(AssertionError):
        r.printed(rows,{},'r',dict(sha='h'))


def test_output(tmp_path,monkeypatch):
    monkeypatch.setattr(r.p,'HOME',tmp_path.resolve())
    data={name+'.md':b'0\n' for name in r.NAMES}
    for bad in (b'',b'0\n'*501,b'x'*r.LIMIT):
        with pytest.raises(AssertionError):
            r.output(dict(data,**{'MASKS.md':bad}))
    assert not list(tmp_path.iterdir())
    first=r.output(data)
    assert set(first['pages'])==set(data)
    assert all(v['lines']==1 and v['sha']==r.digest(b'0\n') for v in first['pages'].values())
    with pytest.raises(AssertionError):
        r.output(data)


def test_fake_render():
    from narrative07 import omissions as o
    from narrative07.test_s5_masks07 import fake
    rows=dict(ticker_year=[dict(t=str(i)) for i in range(17)],support=[],exclusions=[])
    for prefix in ('','E_'):
        for name in o.LABELS:
            for part in o.PARTS:
                row=dict(fake(0),part=part,book=prefix+name)
                rows['support'].append(row)
                for key in list(o.YEARS[part])+[str(i) for i in range(17)]:
                    rows['exclusions'].append(dict(row,excluded=key))
    assert 160<len(o.report(rows).splitlines())<200

"""Use artificial aggregates only. Distinguish an unavailable effect, exact zero and a small effect."""
import pytest

from audit_s502_totals import contrast,EXPORTS,published,verify


@pytest.mark.parametrize('mode,count',[('matrix',36),('cash',0),('positive',0)])
def test_synthetic_exports(mode,count):
    tables = published(mode,EXPORTS[mode])
    result = verify(tables,False)
    assert result['tables']==31 and result['supported']==count
    entry = tables['stage'][0]
    entry['coverage'] = not entry['coverage']
    with pytest.raises(ValueError,match='gate'):
        verify(tables,False)


def test_exact_support():
    first = published('matrix',EXPORTS['matrix'])['support'][0]
    assert contrast(first)>0
    row = dict(first,sign=0,num='0',den='1',contrast=0.)
    assert contrast(row)==0
    tiny = dict(row,num='1',den=str(2**90),sign=1,contrast=2.**-90)
    assert contrast(tiny)>0
    for fields in (dict(sign=0),dict(contrast=0.),dict(num='2',den=str(2**91)),
                   dict(yes_matched_dates=19),dict(no_matched_tickers=4)):
        with pytest.raises(ValueError):
            contrast(dict(tiny,**fields))
    empty = published('cash',EXPORTS['cash'])['support'][0]
    assert contrast(empty) is None
    with pytest.raises(ValueError):
        contrast(dict(empty,contrast=0.))

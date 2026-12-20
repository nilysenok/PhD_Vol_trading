import pytest

from audit_s501_study import ROOT, S5_RUN, lines, read, verify


@pytest.mark.parametrize('mode',['cash','positive'])
def test_synthetic_study(mode):
    log=ROOT/f'audit01/audit05_{mode}_01.jsonl'
    assert verify(lines(read(log)),S5_RUN/log.stem,mode)['files']==48


@pytest.mark.parametrize('bad',['order','approval','missing','tables','tolerance','calls','hash'])
def test_bad_study(bad):
    log=ROOT/'audit01/audit05_cash_01.jsonl'
    rows=lines(read(log))
    if bad=='order':
        rows[3],rows[4]=rows[4],rows[3]
    elif bad=='approval':
        rows[-1]['advance']=True
    elif bad=='missing':
        rows.pop(4)
    elif bad=='tables':
        del rows[-2]['files']['scores']
    elif bad=='tolerance':
        rows[-1]['maximum']['scores']=3e-12
    elif bad=='calls':
        rows[5]['calls']=1
    else:
        rows[-2]['files']['scores']['sha256']='0'*64
    with pytest.raises(ValueError):
        verify(rows,S5_RUN/log.stem,'cash')

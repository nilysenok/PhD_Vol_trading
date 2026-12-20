"""Use the synthetic pair logs, including empty paths, with no R inputs."""
import pytest

from audit_pair01 import HERE, S5_RUN, screen, s5_result, lines, read


def fixture6(mode):
    return lines(read(S5_RUN.parent/f'S6/S601_test_{mode}_02.jsonl'))[-2]


def fixture5(mode):
    return lines(read(HERE/f'S5/candidate/{mode}02.jsonl'))[-1]['result']


@pytest.mark.parametrize('mode',['cash','positive'])
def test_generated_pair(mode):
    assert len(screen(fixture6(mode))['centers'])==3
    assert s5_result(fixture5(mode))['books']==17


@pytest.mark.parametrize('issue',['target','money','stage','bool'])
def test_reject_changed_cutoff_or_status(issue):
    row = fixture6('positive')
    center = row['decision']['C']
    if issue=='target':
        center['all_targets']=True
    elif issue=='money':
        center['money'].popitem()
    elif issue=='bool':
        center['primary']['years']=0
    else:
        center['stage']='CONTINUE'
    with pytest.raises(ValueError):
        screen(row)


@pytest.mark.parametrize('issue',['missing','size','removed'])
def test_reject_bad_control_or_trade_count(issue):
    result = fixture5('positive')
    if issue=='missing':
        del result['books']['E_B']
    elif issue=='size':
        result['books']['E_REF']['trades']+=1
    else:
        result['books']['B']['removed']=-1
    with pytest.raises(ValueError):
        s5_result(result)

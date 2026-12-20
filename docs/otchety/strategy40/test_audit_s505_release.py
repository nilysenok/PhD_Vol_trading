import json
import pytest

from audit_s505_contrasts import contrast, coverage
from audit_s505_release import BASE, PUBLISHED, artificial, balances, graph, lines, read, records, table


def sample(*names):
    folder=BASE/'published505_matrix_01'
    end=lines(read(folder.with_suffix('.jsonl'),PUBLISHED['matrix']))[-1]
    return {k:table(folder,k,end['files'][k])[0] for k in names}


def test_s505_released_fixtures():
    artificial()


@pytest.mark.parametrize('which',['mean','interaction','prefix','screen'])
def test_s505_four_cell_contrasts(which):
    r=next(r for r in sample('support')['support'] if r['sides']==4)
    if which=='mean':
        x=json.loads(r['means'])
        x[0][1]='999'
        r['means']=json.dumps(x)
    elif which=='interaction':
        x=json.loads(r['contrasts'])
        x[3]['ratios'][0][0]='999'
        r['contrasts']=json.dumps(x)
    elif which=='prefix':
        r['prefix']='[]'
    else:
        r['matched3_dates']=19
    with pytest.raises(ValueError):
        coverage(r)
        contrast(r)


@pytest.mark.parametrize('which',['night','state','lost'])
def test_s505_reserves(which):
    tables=sample('reserve','delay','components')
    if which=='night':
        next(r for r in tables['delay'] if r['kind']=='NIGHT')['daylight']+=1
    elif which=='state':
        next(r for r in tables['components'] if r['state']=='X')['state']='Y'
    else:
        tables['reserve'][0]['wanted_lost']+=1
    with pytest.raises(ValueError):
        balances(tables)


def test_s505_published_sign_kept_even_if_decision_equal():
    data=sample('scores','dominance')
    r=next(r for r in data['dominance'] if r['axes']=='annual')
    r['axes']=''
    with pytest.raises(ValueError,match='displayed discrepancy'):
        graph(data['scores'],data['dominance'],records())

import json
import pytest

from audit_s505_contrasts import contrast, coverage
from audit_s505_release import advances
from audit_s505_release import BASE, PUBLISHED, artificial, balances, graph, lines, read, records, rights, table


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


@pytest.mark.parametrize('which',['failed','money','day','retry','primary','evening'])
def test_s505_money_requirements(which):
    tables=sample('slices','states','stage','differences')
    assert advances(tables)==16
    r=next(r for r in tables['stage'] if r['book']=='E_A')
    r[which]='invalid' if which in ('retry','failed') else not r[which]
    with pytest.raises(ValueError):
        advances(tables)


def test_s505_denominator_before_and_after_cancellations():
    accounts=rights(sample('reserve')['reserve'])
    def totals(bucket):
        return [sum(v for ((book,_),group,f),v in accounts.items()
                    if book=='E_M' and group==bucket and f==k)
                for k in ('accepted','need_full','different','reserve_denied','strict')]
    assert totals('purchase')==[3150,1629,1620,1629,1521]
    assert totals('cancel')==[1015,558,558,558,0]
    assert totals('other')==[0]*5


@pytest.mark.parametrize('which',['X','Y','funded','again','shortfall','denominator'])
def test_s505_first_order_reconciliation(which):
    rows=sample('reserve')['reserve']
    if which in ('X','Y'):
        r=next(r for r in rows if r['state']==which and r['eligible']>1)
        r['eligible']-=1
        r['first_lost']+=1
    elif which=='funded':
        next(r for r in rows if r['strict'])['strict']-=1
    elif which=='again':
        next(r for r in rows if r['state']=='X')['own_denial']=1
    elif which=='shortfall':
        next(r for r in rows if r['need_full'])['full_deficit']=0
    else:
        next(r for r in rows if r['outcome']=='CANCEL')['wanted']=1
    with pytest.raises(ValueError):
        rights(rows)

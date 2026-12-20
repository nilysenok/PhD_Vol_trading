from peer605.pair_diag import check_pairs,PRIMARY
import pytest


def data():
    select=[*sorted(PRIMARY),*(('other',str(j),'R1') for j in range(18))]
    rows=[]
    for a,b,p in select:
        main=(a,b,p) in PRIMARY
        row=dict(a=a,b=b,part=p)
        for k in ('X','K','net'):
            row[k+'_a']='1'
            row[k+'_b']='0'
            row['delta_'+k]='1'
            if k!='net':
                row['pass_'+k]='PASS' if main else ''
                for grid in ('B4','B7'):
                    for f in ('n','nmax'):
                        row[f'{k}_{grid}_{f}']='1' if main else ''
        rows.append(row)
    return rows


def test_strict_at_small_gap():
    t=data()
    assert not check_pairs(t)['disagreements']
    t[0].update(X_a='1e-22',delta_X='-1e-22')
    reasons=[x[4] for x in check_pairs(t)['disagreements']]
    assert reasons==['delta','gate_delta']
    t[0].update(X_a='-1e-22',delta_X='1e-22')
    assert [x[4] for x in check_pairs(t)['disagreements']]==['delta','gate_diff']


@pytest.mark.parametrize('i,k,v',[(0,'pass_X',''),(0,'pass_K','invalid'),(1,'K_B7_n',''),
                            (38,'X_B7_nmax','0'),(55,'pass_X','REJECT'),(3,'X_B4_nmax','17')])
def test_field_set(i,k,v):
    t=data()
    t[i][k]=v
    with pytest.raises(ValueError):
        check_pairs(t)

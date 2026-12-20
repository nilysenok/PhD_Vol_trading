import pytest
from audit_s506_matrix import CAP, MIB, RESERVE, check_meter, signature, timing, verify
from audit_c131 import HERE


def record():
    free=20*2**30
    samples=[[1,'INITIAL',free,0,0,0,0,0,0,0,'OBSERVE'],
             [2,'CHECK',free-120,120,120,10,5,0,0,0,'PASS'],
             [3,'CHECK',free+500,0,120,20,8,0,0,0,'PASS'],
             [4,'CHECK',free+400,100,220,25,11,0,0,0,'PASS']]
    fields='ns phase free fall observed estimate logical remaining charge physical cause'.split()
    meter=dict(fields=fields,records=samples,sha256=signature(samples),role='author',reserve=RESERVE,
               pending=CAP,limit=CAP-10*MIB,oracle=2*MIB)
    return dict(observed=220,charged=220,logical=11,estimate=25,role='author',measure=meter,
                meter_summary=dict(observed=220,count=4,minimum=free-120,maximum_drop=120,stops=[]))


def test_meter_counts_drops_while_ignoring_free_space_recovery():
    assert check_meter(record())['observed']==220


@pytest.mark.parametrize('which,value',[(0,1),(1,'INITIAL'),(3,120),(4,119),(8,CAP),(9,20*2**30),(10,'STOP')])
def test_bad_meter_even_after_resigning(which,value):
    entry=record()
    data=entry['measure']
    data['records'][2][which]=value
    data['sha256']=signature(data['records'])
    with pytest.raises(ValueError):
        check_meter(entry)


def test_matrix_totals():
    c=verify()
    assert c['zeros']==1720 and c['sign_changes']==1486 and c['minimum_dates']==68


def test_timing_table():
    text=(HERE/'S506_TIMING.md').read_text()
    rows=list(timing())
    assert [r[:2] for r in rows]==[('cash',0),('positive',492),('matrix',21420)]
    for mode,count,old,new,ratio,gap,elapsed in rows:
        cells=[mode,f'{count:,}'.replace(',',' '),f'{old:.3f}',f'{new:.3f}',f'{ratio:.2f}',
               f'{gap:.3f}',f'{elapsed:.3f}']
        assert ('| '+' | '.join(cells)+' |').replace('.',',') in text

"""Independent literal artificial maps, inclusive windows, pairs and Decimal."""
from decimal import Decimal
from datetime import date
from io import BytesIO
from zipfile import ZipFile
from ..source_alfred_bulk_civil_audit import reader as R
from ..source_alfred_bulk_civil_audit.diagnostics import summarize
from ..source_alfred_bulk_parity.metadata import ParityStop
from ..source_alfred_bulk_parity.synthetic import README


def denied(call):
    try:call()
    except (ParityStop,ValueError,AssertionError):return
    raise AssertionError('mutation accepted')


def blob(rows,headers=None):
    text=(headers or 'observation_date,VIXCLS_20140607,VIXCLS_20180103')+'\n'
    text+='\n'.join(','.join(r) for r in rows)+'\n'
    out=BytesIO()
    with ZipFile(out,'w') as archive:
        archive.writestr('README.txt',README);archive.writestr('vintages_starting_2014-06-07.csv',text)
    return out.getvalue()


def run():
    row=dict(series='VIXCLS',vintages='2014-06-07 2018-01-03',obs_start='2014-05-17',obs_end='2018-01-03')
    rows=[['2014-05-17','-2','OTHER_OUTSIDE_WINDOW'],['2014-05-18','','not_selected'],
        ['2014-06-05','0','opaque'],['2014-06-07','.','opaque'],
        ['2017-12-13','','1.00000000000000000000000000001'],['2018-01-03','','2']]
    actual=R.maps(blob(rows),row)
    literal={('VIXCLS','2014-06-07'):{'2014-05-17':Decimal('-2'),'2014-06-05':Decimal('0')},
        ('VIXCLS','2018-01-03'):{'2017-12-13':Decimal('1.00000000000000000000000000001'),'2018-01-03':Decimal('2')}}
    assert actual==literal
    changed=[list(r) for r in rows];changed[0][2]='different_unused_later_value'
    assert R.maps(blob(changed),row)==literal
    for token in ('0','-1','SECRET'):
        bad=[list(r) for r in rows];bad[-1][1]=token;calls=[]
        def spy(x):calls.append(x);return Decimal(x)
        denied(lambda:R.maps(blob(bad),row,number=spy));assert not calls
    for token in ('NaN','Infinity','bad'):
        bad=[list(r) for r in rows];bad[0][1]=token;denied(lambda:R.maps(blob(bad),row))
    assert R.compare_maps(literal,literal)==2
    for candidate in ({('VIXCLS','2014-06-07'):{'2014-06-05':Decimal('0')}},
        {('VIXCLS','2014-06-07'):{**literal[('VIXCLS','2014-06-07')],'2014-06-06':Decimal('0')}},
        {('VIXCLS','2018-01-03'):{'2017-12-13':Decimal('1.00000000000000000000000000002'),'2018-01-03':Decimal('2')}}):
        denied(lambda candidate=candidate:R.compare_maps(literal,candidate))
    a=R.state('VIXCLS','2014-06-07',literal[('VIXCLS','2014-06-07')])
    assert a['known'] is True and a['value']==0 and a['age_at_origin_days']==4 and a['age_at_vintage_days']==2
    empty=R.state('VXVCLS','2014-06-07',{});assert not empty['known'] and empty['value'] is None
    pairs={('VIXCLS','2014-06-07'):a,('VXVCLS','2014-06-07'):empty}
    assert not R.pairs(pairs)[0]['aligned']
    pairs[('VXVCLS','2014-06-07')]=R.state('VXVCLS','2014-06-07',{'2014-06-05':Decimal('-5')})
    assert R.pairs(pairs)[0]['aligned']
    pairs[('VXVCLS','2014-06-07')]=R.state('VXVCLS','2014-06-07',{'2014-06-04':Decimal('-5')})
    assert not R.pairs(pairs)[0]['aligned']
    diagnostic=summarize(pairs)
    assert diagnostic['paired_domain']=={'NOT_ALIGNED':1}
    assert diagnostic['by_series']['VIXCLS']['zero']==1
    assert diagnostic['by_series']['VXVCLS']['negative']==1
    assert diagnostic['no_log_or_ratio_computed'] and diagnostic['no_hidden_drop']
    return dict(passed=True,full_windows_exact_Decimal=True,no_tolerance_or_fill=True,
        inclusive_boundaries=True,future_before_Decimal=True,zero_negative_finite=True,
        paired_same_observation_only=True,actual_source_cells_read=0)


if __name__=='__main__':print(run())

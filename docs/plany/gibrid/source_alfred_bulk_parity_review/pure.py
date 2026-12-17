"""Independent artificial source-only exact-parity fixtures; actual CSV bodies closed."""
from hashlib import sha256
from decimal import Decimal
from io import BytesIO
from zipfile import ZipFile,ZIP_DEFLATED
from ..source_alfred_bulk_parity.metadata import Schema,ParityStop
from ..source_alfred_bulk_parity.parity import compare
S=Schema('VIXCLS',('2014-06-07','2018-01-03'),'2014-05-17','2018-01-03','README.txt','data.csv')
TEXT='Series ID: VIXCLS\nOutput Format: Observations by Vintage Date, All Observations\nUnits\nIndex 2014-04-17 Current\nFrequency\nDaily, Close 2010-11-22 Current\nVintage Dates Specified:\n----------\n2014-06-07\n2018-01-03\n----------\n'
HEADER='observation_date,VIXCLS_20140607,VIXCLS_20180103\n'
ROWS='2014-05-30,10,UNPARSED_OUTSIDE_REF\n2014-06-06,12,UNPARSED_OUTSIDE_REF\n2017-12-29,.,13\n2018-01-03,.,14\n'


def bundle(rows=ROWS,header=HEADER,text=TEXT):
    out=BytesIO()
    with ZipFile(out,'w',ZIP_DEFLATED) as z:z.writestr('README.txt',text);z.writestr('data.csv',header+rows)
    return out.getvalue()


def inputs(first='2014-05-30,1E1\n2014-06-06,12.000\n',second='2017-12-29,13\n2018-01-03,14\n'):
    data={'a.csv':('observation_date,VIXCLS_20140607\n'+first).encode(),
          'b.csv':('observation_date,VIXCLS_20180103\n'+second).encode()}
    bindings=[dict(series='VIXCLS',vintage=v,observation_start=s,observation_end=v,body=k,body_sha256=sha256(data[k]).hexdigest())
        for k,v,s in [('a.csv','2014-06-07','2014-05-17'),('b.csv','2018-01-03','2017-12-13')]]
    return bindings,data


def run():
    seen=[]
    def number(x):seen.append(x);return Decimal(x)
    def execute(blob=None,args=None):
        a,b=args or inputs();return compare(blob or bundle(),S,a,b,number=number)
    def reject(blob=None,args=None,pre=True):
        seen.clear()
        try:execute(blob,args)
        except ParityStop as e:reason=e
        else:raise AssertionError('unsafe/mismatched source parity accepted')
        if pre:assert not seen,'numeric conversion occurred before ALL structural/hash/grid gates'
        return reason
    ok=execute();assert ok['passed'] and len(seen)==8
    assert 'UNPARSED_OUTSIDE_REF' not in seen and ok['outside_reference_numeric_cells_parsed'] is False
    reject(bundle(ROWS.replace('2017-12-29,.,13','2017-12-29,0,13')))
    reject(bundle(ROWS.replace('2017-12-29,.,13','2017-12-29,SECRET_NOT_A_NUMBER,13')))
    reject(bundle(header=HEADER.replace('VIXCLS_20140607','VIXCLS_20261216')))
    reject(bundle(text=TEXT.replace('All Observations','New and Revised Observations Only')))
    reject(bundle(ROWS+'2018-01-04,.,15\n'))
    reject(bundle(ROWS+'2018-01-03,.,14\n'))
    reject(bundle('2014-06-06,12,x\n2014-05-30,10,x\n2017-12-29,.,13\n2018-01-03,.,14\n'))
    a,b=inputs();a[1]['body_sha256']='bad';reject(args=(a,b))
    a,b=inputs();a[0]['observation_start']='2014-05-30';reject(args=(a,b))
    # Full grids differ even where the extra row is provider NA, in either direction.
    e=reject(bundle('2014-05-29,.,x\n'+ROWS));assert e.details['stage']=='FULL_OLD_WINDOW_GRID'
    a,b=inputs(first='2014-05-29,.\n2014-05-30,10\n2014-06-06,12\n');reject(args=(a,b))
    reject(bundle(ROWS.replace('2014-05-30,10','2014-05-30,10.00000000000000000000000000001')),pre=False)
    a,b=inputs(first='2014-05-30,.\n2014-06-06,12\n');reject(args=(a,b),pre=False)
    # Equal NA tokens may differ in rendering; zero never becomes missing.
    a,b=inputs(first='2014-05-30,.\n2014-06-06,12\n')
    na=execute(bundle(ROWS.replace('2014-05-30,10','2014-05-30,')),(a,b));assert na['reference_windows'][0]['na']==1
    a,b=inputs(first='2014-05-30,0\n2014-06-06,12\n')
    zero=execute(bundle(ROWS.replace('2014-05-30,10','2014-05-30,0')),(a,b));assert zero['reference_windows'][0]['known']==2
    return dict(passed=True,actual_csv_rows_read=0,all_future_geometry_before_Decimal=True,
        full_old_window_not_intersection=True,absent_row_not_NA=True,exact_decimal_no_tolerance=True,
        zero_not_missing=True,no_fill=True,outside_reference_numeric_not_parsed=True)

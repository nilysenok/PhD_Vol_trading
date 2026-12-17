"""Independent artificial civil-bank projection and durable-budget tests."""
from datetime import date
from decimal import Decimal,InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io,zipfile
from ..source_alfred_bulk_civil import table,schema,spec
from ..source_alfred_bulk_civil.journal import Store
from ..source_alfred_bulk_civil.archive import BulkArchive,IncompleteCollection,SourceNotAdmitted


def denied(call):
    try:call()
    except (AssertionError,ValueError,RuntimeError,FileExistsError):return
    raise AssertionError('mutation accepted')


def pack(columns,rows,mutate=None):
    ds=columns
    row=dict(series='VIXCLS',vintages=' '.join(ds),obs_start='2014-05-17',obs_end=ds[-1])
    readme=('Series ID: VIXCLS\nTitle: CBOE Volatility Index: VIX\n'
        'Output Format: Observations by Vintage Date, All Observations\n'
        'Units\nIndex 2014-04-17 Current\nFrequency\nDaily, Close 2010-01-01 Current\n'
        'Vintage Dates Specified:\n'+ '\n'.join(ds)+'\n')
    if mutate:readme=mutate(readme)
    text='observation_date,'+','.join('VIXCLS_'+d.replace('-','') for d in ds)+'\n'
    text+='\n'.join(','.join(r) for r in rows)+'\n'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as archive:
        archive.writestr('README.txt',readme);archive.writestr('vintages.csv',text)
    body=out.getvalue();return body,row,schema.metadata(body,row)


def run():
    d,e='2014-06-07','2014-06-08'
    base=[['2014-05-17','123'],['2014-06-04','-2'],['2014-06-05','0'],['2014-06-07','.']]
    one=pack([d],base)
    for old,new in (('All Observations','New and Revised Observations'),('Index 2014','Percent 2014'),
        ('Daily, Close','Monthly'),('Index 2014-04-17','Index 2014-06-01')):
        denied(lambda old=old,new=new:pack([d],base,lambda x:x.replace(old,new)))
    literal=[(date(2014,5,17),Decimal('123')),(date(2014,6,4),Decimal('-2')),(date(2014,6,5),Decimal('0'))]
    assert table.selected(*one,d,True)==literal
    two=pack([d,e],[r+['UNPARSED_OTHER'] for r in base]+[['2014-06-08','','OTHER']])
    assert table.selected(*two,d,True)==literal
    extra=pack([d,e],[['2014-05-17','123','garbage'],['2014-05-18','','garbage'],
        ['2014-06-04','-2','garbage'],['2014-06-05','0','garbage'],['2014-06-07','','garbage'],['2014-06-08','.','garbage']])
    assert table.selected(*extra,d,True)==literal
    # Full geometry and future validation precede any candidate Decimal call.
    bad=pack([d,e],[['2014-06-04','-2',''],['2014-06-08','1','']])
    with patch.object(table,'Decimal',side_effect=AssertionError('premature Decimal')) as convert:
        denied(lambda:table.selected(*bad,d,True));convert.assert_not_called()
    for token in ('NaN','Infinity','-Infinity','bad'):
        sample=pack([d],[['2014-06-04',token]])
        try:table.selected(*sample,d,True)
        except (InvalidOperation,AssertionError):pass
        else:raise AssertionError('invalid finite admitted')
    assert table.selected(*pack([d],[['2014-06-04','.']]),d,True)==[]
    denied(lambda:table.selected(*one,d,False))
    # Decimal canonicalization must be exact and independent of precision/trailing zero.
    assert table.digest([(date(2014,6,4),Decimal('1.000'))])==table.digest([(date(2014,6,4),Decimal('1'))])
    assert table.digest([(date(2014,6,4),Decimal('-0'))])==table.digest([(date(2014,6,4),Decimal('0.00'))])
    with TemporaryDirectory() as tmp:
        store=Store(Path(tmp));store.initialize();store.reserve('x',10)
        denied(lambda:store.reserve('x',10));denied(lambda:store.consume('x',11))
        store.consume('x',3);store.finish('x','STOP');s=store.snapshot()
        assert s['done_bytes']==3 and not s['holds'];denied(lambda:store.reserve('x',10))
        store.stop();denied(lambda:store.reserve('y',10))
    rows=spec.batches();assert len(rows)==28
    with TemporaryDirectory() as tmp:
        archive=BulkArchive(tmp,rows,numeric_source_authorized=True)
        try:archive.state('2014-06-09','VIXCLS')
        except IncompleteCollection:pass
        else:raise AssertionError('absent carrier became empty finite')
        denied(lambda:BulkArchive(tmp,rows).state('2014-06-09','VIXCLS'))
    assert spec.TOTAL_CAP==2*(500000+1)+28*(512000+16384+2)==15794810
    for target in ('https://evil.example/x','https://alfred.stlouisfed.org/graph/%73ave.php',
        'https://alfred.stlouisfed.org/artifact?action=%73ave'):
        assert not spec.artifact_allowed(target,'VIXCLS')
    assert spec.artifact_allowed('https://alfred.stlouisfed.org/artifact?file=opaque','VIXCLS')
    return dict(passed=True,column_locality=True,full_geometry_before_decimal=True,
        no_collection_is_not_empty=True,budget_no_repeat=True,artificial_only=True)

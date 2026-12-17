"""Artificial quote tests: column locality, finite semantics, prefix invariance."""
from datetime import date,timedelta
from decimal import Decimal
import io,zipfile
from unittest.mock import patch
from . import table,schema


def pack(ds,records):
    row=dict(series='VIXCLS',vintages=' '.join(ds),obs_start='2014-05-17',obs_end=ds[-1])
    readme='Series ID: VIXCLS\nOutput Format: Observations by Vintage Date, All Observations\nUnits\nIndex 2014-04-17 Current\nFrequency\nDaily, Close 2010-01-01 Current\nVintage Dates Specified:\n----------\n'+'\n'.join(ds)+'\n----------\n'
    header='observation_date,'+','.join('VIXCLS_'+d.replace('-','') for d in ds)+'\n'
    csv=header+'\n'.join(','.join(r) for r in records)+'\n'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',readme);z.writestr('vintages.csv',csv)
    body=out.getvalue();return body,row,schema.metadata(body,row)


def main():
    first,second='2014-06-07','2014-06-08'
    prefix=pack([first],[['2014-06-04','-2'],['2014-06-05','0'],['2014-06-06','.']])
    full=pack([first,second],[['2014-06-04','-2','OPAQUE_OTHER_COLUMN'],
        ['2014-06-05','0','CHANGED_LATER_QUOTE'],['2014-06-06','.',''],['2014-06-08','','15']])
    a=table.selected(*prefix,first,True);b=table.selected(*full,first,True)
    assert a==b==[(date(2014,6,4),Decimal('-2')),(date(2014,6,5),Decimal('0'))]
    assert table.digest(a)==table.digest(b)
    # Union-added raw missing rows and latest-row NA do not alter finite state.
    changed=pack([first,second],[['2014-06-04','-2','999'],['2014-06-05','0','-999'],
        ['2014-06-06','',''],['2014-06-07','.',''],['2014-06-08','.','0']])
    assert table.selected(*changed,first,True)==a
    empty=pack([first],[['2014-06-04','.'],['2014-06-05','']])
    assert table.selected(*empty,first,True)==[]
    raw=schema.members(prefix[0])
    for before,after in ((b'All Observations',b'New and Revised Observations'),
                         (b'Index 2014-04-17',b'Percent 2014-04-17'),
                         (b'Daily, Close',b'Monthly'),
                         (b'Index 2014-04-17',b'Index 2015-04-17')):
        altered=io.BytesIO()
        with zipfile.ZipFile(altered,'w') as archive:
            for name,content in raw.items():
                archive.writestr(name,content.replace(before,after) if name=='README.txt' else content)
        try:schema.metadata(altered.getvalue(),prefix[1])
        except AssertionError:pass
        else:raise AssertionError('artifact attribute drift must STOP before numeric parsing')
    bad=pack([first,second],[['2014-06-04','-2',''],['2014-06-08','1','0']])
    with patch.object(table,'Decimal',side_effect=AssertionError('premature Decimal')) as convert:
        try:table.selected(*bad,first,True)
        except AssertionError:pass
        else:raise AssertionError('selected future cell must STOP')
        convert.assert_not_called()
    try:table.selected(*prefix,first,False)
    except AssertionError:pass
    else:raise AssertionError('no implicit numeric admission')
    print('PASS: finite-only negative/zero/unknown/union-row/physical-prefix/later-column invariance; artificial only')


if __name__=='__main__':main()

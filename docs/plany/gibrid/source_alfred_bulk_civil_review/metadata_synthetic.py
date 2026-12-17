"""Exercise literal metadata inspector with opaque non-UTF8 observation bytes."""
from io import BytesIO
from zipfile import ZipFile
from .pure import pack,denied
from .actual_metadata import inspect


def run():
    body,row,expected=pack(['2014-06-07','2014-06-08'],[['2014-06-04','1','2']])
    assert inspect(body,row)==expected
    with ZipFile(BytesIO(body)) as archive:
        names=archive.namelist();values={n:archive.read(n) for n in names}
    data='vintages.csv';header=values[data].partition(b'\n')[0]
    values[data]=header+b'\nINVALID_DATE,\xff,SECRET_NOT_A_NUMBER\n'
    def repack(files):
        output=BytesIO()
        with ZipFile(output,'w') as archive:
            for k,v in files.items():archive.writestr(k,v)
        return output.getvalue()
    result=inspect(repack(values),row)
    assert result['header']==expected['header'] and result['numeric_values_parsed'] is False
    assert result['actual_row_window_verified'] is False
    for old,new in ((b'All Observations',b'New and Revised Observations'),(b'Index 2014',b'Percent 2014'),
        (b'Daily, Close',b'Monthly'),(b'Index 2014-04-17',b'Index 2014-06-01')):
        bad={**values,'README.txt':values['README.txt'].replace(old,new)}
        denied(lambda bad=bad:inspect(repack(bad),row))
    return dict(passed=True,CSV_observation_bytes_opaque=True,metadata_mutations=4,network_calls=0)


if __name__=='__main__':print(run())

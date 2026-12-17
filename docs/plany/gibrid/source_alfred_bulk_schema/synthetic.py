"""Synthetic README grammar only, no actual CSV values or network."""
import io
import zipfile
from docs.plany.gibrid.source_alfred_bulk_pilot.contract import zip_metadata


def artifact(footer):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as archive:
        archive.writestr('README.txt','Series ID: VIXCLS\nFile Created: 2026-12-16\nUnits Index Current\n'+footer)
        archive.writestr('vintages_starting_2014-06-07.csv',
            b'observation_date,VIXCLS_20140607,VIXCLS_20180103\n\xffOPAQUE_ROWS_NOT_DECODED\n')
    return out.getvalue()


def main():
    correct='Vintage Dates Specified:\n----------\n2014-06-07\n2018-01-03\n----------\n'
    value=zip_metadata(artifact(correct))
    assert value['readme_vintages']==['2014-06-07','2018-01-03'] and not value['numeric_values_parsed']
    for wrong in (correct+'2026-12-16\n',correct.replace('2014-06-07','2026-12-16'),
                  correct.replace('Vintage Dates Specified:','Notes about Vintage Dates Specified:')):
        try: zip_metadata(artifact(wrong))
        except AssertionError: pass
        else: raise AssertionError('malformed/current/ambiguous section must STOP')
    print('PASS README Specified footer/original headings/current-generation-date separation/opaque rows; HTTP0')


if __name__=='__main__': main()

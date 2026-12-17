"""Literal artificial forensic prefixes preserve, never validate, future evidence."""
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
from ..source_alfred_bulk_civil_forensic.reader import raw_prefixes
from ..source_alfred_bulk_civil_audit.reader import parse_maps,compare_maps
from ..source_alfred_bulk_civil_audit_review.pure import denied
from ..source_alfred_bulk_parity.synthetic import README
from ..source_alfred_bulk_civil_audit.reader import raw_maps


def run():
    row=dict(batch_id='SYNTHETIC',series='VIXCLS',vintages='2014-06-07 2018-01-03',obs_start='2014-05-17',obs_end='2018-01-03')
    text='observation_date,VIXCLS_20140607,VIXCLS_20180103\n2014-05-17,-2,UNUSED\n2014-06-05,0,UNUSED\n2018-01-03,999,1.00000000000000000000000000001\n'
    out=BytesIO()
    with ZipFile(out,'w') as archive:
        archive.writestr('README.txt',README);archive.writestr('vintages_starting_2014-06-07.csv',text)
    body=out.getvalue();prefixes,trace=raw_prefixes(body,row)
    assert prefixes=={('VIXCLS','2014-06-07'):{'2014-05-17':'-2','2014-06-05':'0'},
        ('VIXCLS','2018-01-03'):{'2018-01-03':'1.00000000000000000000000000001'}}
    assert trace==[dict(batch_id='SYNTHETIC',series='VIXCLS',vintage='2014-06-07',observation_date='2018-01-03',
        token_category='NUMBER_LIKE_STRING',raw_token_sha256=sha256(b'999').hexdigest())]
    seen=[]
    def number(x):seen.append(x);return Decimal(x)
    finite=parse_maps(prefixes,number=number)
    assert '999' not in seen and len(seen)==3
    assert compare_maps(finite,finite)==2
    denied(lambda:compare_maps(finite,{('VIXCLS','2014-06-07'):{'2014-06-05':Decimal('0')}}))
    denied(lambda:raw_maps(body,row))  # Original future gate still rejects SAME bytes.
    return dict(passed=True,forensic_only=True,future_trace_preserved=True,
        no_future_token_Decimal=True,full_past_maps_exact=True,original_generic_gate_still_FAIL=True,
        no_production_states=True,actual_source_numeric_reads=0,network_calls=0)


if __name__=='__main__':print(run())

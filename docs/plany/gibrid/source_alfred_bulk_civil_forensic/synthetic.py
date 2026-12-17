"""Artificial forensic semantics; zero actual source values or HTTP."""
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
import io,zipfile,json,socket
from . import admission as A
from .reader import raw_prefixes
from .runner import run
from ..source_alfred_bulk_civil_audit.reader import parse_maps,compare_maps
from ..source_alfred_bulk_parity.synthetic import README,BULK
from ..source_alfred_bulk_parity.metadata import ParityStop
HERE=Path(__file__).resolve().parent
ROW=dict(batch_id='ARTIFICIAL',series='VIXCLS',vintages='2014-06-07 2018-01-03',obs_start='2014-05-17',obs_end='2018-01-03')

def blob(data):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',README);z.writestr('vintages_starting_2014-06-07.csv',data)
    return out.getvalue()

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        data=BULK.replace('2018-01-03,.,12','2018-01-03,FORBIDDEN_FUTURE_TOKEN,12')
        raw,trace=raw_prefixes(blob(data),ROW)
        assert len(trace)==1 and trace[0]['token_category']=='OTHER_RAW_STRING'
        assert 'FORBIDDEN_FUTURE_TOKEN' not in json.dumps(trace)
        calls=[]
        def spy(x):calls.append(x);return Decimal(x)
        finite=parse_maps(raw,number=spy)
        assert 'FORBIDDEN_FUTURE_TOKEN' not in calls
        assert finite[('VIXCLS','2014-06-07')]=={'2014-06-06':Decimal('11')}
        assert compare_maps(finite,finite)==2
        for mutation in ({('VIXCLS','2014-06-07'):{'2014-06-05':Decimal('11')}},
                         {('VIXCLS','2014-06-07'):{'2014-06-06':Decimal('11.0000000000000000000000001')}}):
            try:compare_maps(finite,mutation)
            except ParityStop:pass
            else:raise AssertionError('fullsupport/exactvalue mutation admitted')
        for token in ('0','-1'):
            raw,trace=raw_prefixes(blob(data.replace('11.000',token)),ROW)
            assert parse_maps(raw)[('VIXCLS','2014-06-07')]['2014-06-06']==Decimal(token)
        raw,trace=raw_prefixes(blob(data.replace('11.000','NaN')),ROW)
        try:parse_maps(raw)
        except ParityStop:pass
        else:raise AssertionError('past malformed/nonfinite silently dropped')
        with patch.object(Path,'read_bytes',side_effect=AssertionError('actual body before rootgrant')):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('no rootgrant admitted')
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,HTTP=0,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False,
            future_anomaly_preserved=True,production_states_emitted=0)
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: forensic-only prefix fixtures; actual source/model/HTTP0')

if __name__=='__main__':main()

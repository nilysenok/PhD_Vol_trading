"""Artificial-only full-bank audit fixtures; no actual source cell reads."""
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
import io,zipfile,json,socket
from . import admission as A
from .reader import raw_maps,parse_maps,maps,state,pairs,compare_maps
from .runner import run
from ..source_alfred_bulk_parity.synthetic import README,BULK
from ..source_alfred_bulk_parity.metadata import ParityStop
HERE=Path(__file__).resolve().parent
ROW=dict(series='VIXCLS',vintages='2014-06-07 2018-01-03',obs_start='2014-05-17',obs_end='2018-01-03')

def blob(data=BULK):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',README);z.writestr('vintages_starting_2014-06-07.csv',data)
    return out.getvalue()

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        raw=raw_maps(blob(),ROW);finite=parse_maps(raw)
        assert len(finite)==2 and finite[('VIXCLS','2014-06-07')]=={'2014-06-06':Decimal('11')}
        counter=[]
        def spy(x):counter.append(x);return Decimal(x)
        try:maps(blob(BULK.replace('2018-01-03,.,12','2018-01-03,SECRET,12')),ROW,number=spy)
        except ParityStop:pass
        else:raise AssertionError('future raw nonmissing admitted')
        assert not counter
        assert compare_maps(finite,finite)==2
        for mutation in ({('VIXCLS','2014-06-07'):{'2014-06-05':Decimal('11')}},
                         {('VIXCLS','2014-06-07'):{'2014-06-06':Decimal('11.000000001')}}):
            try:compare_maps(finite,mutation)
            except ParityStop:pass
            else:raise AssertionError('support/value mismatch admitted')
        a=state('VIXCLS','2014-06-07',{'2014-06-06':Decimal('11')})
        b=state('VXVCLS','2014-06-07',{'2014-06-06':Decimal('90')})
        assert a['age_at_origin_days']==3 and a['age_at_vintage_days']==1
        assert pairs({('VIXCLS','2014-06-07'):a,('VXVCLS','2014-06-07'):b})[0]['aligned']
        b=state('VXVCLS','2014-06-07',{'2014-06-05':Decimal('90')})
        assert not pairs({('VIXCLS','2014-06-07'):a,('VXVCLS','2014-06-07'):b})[0]['aligned']
        from .diagnostics import summarize
        zero=state('VIXCLS','2014-06-07',{'2014-06-06':Decimal('0')})
        diag=summarize({('VIXCLS','2014-06-07'):zero,('VXVCLS','2014-06-07'):state('VXVCLS','2014-06-07',{'2014-06-06':Decimal('-1')})})
        assert diag['paired_domain']=={'ALIGNED_NONPOSITIVE':1} and diag['by_series']['VIXCLS']['zero']==1
        for token in ('0','-1'):
            assert maps(blob(BULK.replace('11.000',token)),ROW)[('VIXCLS','2014-06-07')]['2014-06-06']==Decimal(token)
        for token in ('NaN','Inf','malformed'):
            try:maps(blob(BULK.replace('11.000',token)),ROW)
            except ParityStop:pass
            else:raise AssertionError('nonfinite silently missing')
        with patch.object(Path,'read_bytes',side_effect=AssertionError('actual body before grant')):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('no grant admitted')
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,HTTP=0,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False)
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: fullcivil bank source audit artificial fixtures; actual cells/model/HTTP0')

if __name__=='__main__':main()

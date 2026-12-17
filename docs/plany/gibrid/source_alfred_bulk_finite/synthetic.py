"""Only artificial values; original strict certificate is not modified."""
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import json,socket
from unittest.mock import patch
from ..source_alfred_bulk_parity.synthetic import archive,refs,SCHEMA,BULK
from ..source_alfred_bulk_parity.metadata import ParityStop
from .finite import compare
HERE=Path(__file__).resolve().parent

def main():
    calls=[];old=socket.socket.connect
    def no_socket(*args,**kw):raise AssertionError('no network')
    socket.socket.connect=no_socket
    def spy(x):calls.append(x);return Decimal(x)
    def stop(blob,bindings=None,bodies=None,pre=True):
        a,b=refs();calls.clear()
        try:compare(blob,SCHEMA,bindings if bindings is not None else a,bodies if bodies is not None else b,number=spy)
        except ParityStop:pass
        else:raise AssertionError('mutation admitted')
        if pre:assert not calls
    try:
        a,b=refs();base=compare(archive(),SCHEMA,a,b)
        assert base['passed'] and not base['strict_grid_parity'] and not base['raw_statuses_equated']
        # Present NA vs absent remains trace, without fabricating a value/date.
        extra=BULK.replace('2014-06-06,11.000,20','2014-06-05,.,20\n2014-06-06,11.000,20')
        out=compare(archive(extra),SCHEMA,a,b)
        t=out['raw_missing_trace'][0]
        assert t['bulk']['status']=='CELL_MISSING_TOKEN' and t['solo']['status']=='ABSENT_ROW' and not t['raw_status_equal']
        assert out['reference_windows'][0]['observation_date']=='2014-06-06'
        assert out['reference_windows'][0]['age_at_vintage_days']==1
        # Terminal missing cannot erase an earlier finite observed date.
        terminal=extra.replace('2014-06-06,11.000,20','2014-06-06,11.000,20\n2014-06-07,.,20')
        assert compare(archive(terminal),SCHEMA,a,b)['reference_windows'][0]['observation_date']=='2014-06-06'
        # No finite values: not fabricated zero, not NO_COLLECTION.
        a,b=refs(first='2014-06-06,.\n')
        empty=compare(archive(BULK.replace('11.000','.')),SCHEMA,a,b)
        assert empty['reference_windows'][0]['projection_status']=='NO_FINITE_IN_WINDOW'
        assert empty['reference_windows'][0]['observation_date'] is None
        stop(archive(extra.replace('2014-06-05,.,20','2014-06-05,10,20')))
        a,b=refs(first='2014-06-05,10\n2014-06-06,11\n');stop(archive(),a,b)
        stop(archive(BULK.replace('2018-01-03,.,12','2018-01-03,NOT_A_NUMBER,12')))
        stop(archive(BULK.replace('VIXCLS_20140607','VIXCLS_20261216')))
        a,b=refs();a[1]['body_sha256']='bad';stop(archive(),a,b)
        a,b=refs();del b['old2.csv'];stop(archive(),a,b)
        stop(archive(BULK.replace('11.000','11.0000000000000001')),pre=False)
        stop(archive(BULK.replace('11.000','NaN')),pre=False)
        a,b=refs(first='2014-06-06,0\n');stop(archive(BULK.replace('11.000','.')),a,b)
        outside=BULK.replace('2018-01-03,.,12','2015-01-05,.,UNPARSED\n2018-01-03,.,12')
        a,b=refs();assert compare(archive(outside),SCHEMA,a,b)['passed']
        from .state import selected_state
        state=selected_state({'2014-06-06':'11'},'2014-06-07',True)
        assert state['value']==Decimal('11') and state['age_at_vintage_days']==1
        assert not any(k in state for k in ('rows','raw_missing_trace','raw_status_equal','latest_row'))
        assert selected_state({'2014-06-05':'.','2014-06-06':'11','2014-06-07':''},'2014-06-07',True)==state
        # Later columns never enter the selected-column API; deleting/changing
        # them or adding NA-only union rows leaves the exact narrow state equal.
        grids=[{'2014-06-06':('11','90')},
            {'2014-06-05':('.','99'),'2014-06-06':('11','WRONG'),'2014-06-07':('','0')},
            {'2014-06-06':('11',)}]
        for grid in grids:
            assert selected_state({d:row[0] for d,row in grid.items()},'2014-06-07',True)==state
        for token in ('0','-1'):
            assert selected_state({'2014-06-06':token},'2014-06-07',True)['value']==Decimal(token)
        for token in ('NaN','Inf','malformed'):
            try:selected_state({'2014-06-06':token},'2014-06-07',True)
            except ParityStop:pass
            else:raise AssertionError('malformed/nonfinite silently dropped')
        assert selected_state({},'2014-06-07',True)['status']=='NO_FINITE_IN_WINDOW'
        try:selected_state({},'2014-06-07',False)
        except ParityStop:pass
        else:raise AssertionError('NO_COLLECTION equated with empty provider')
        calls.clear()
        try:selected_state({'2014-06-06':'11','2014-06-08':'SECRET'},'2014-06-07',True,number=spy)
        except ParityStop:pass
        else:raise AssertionError('future selected cell admitted')
        assert not calls
        from .runner import run
        reads=[]
        def forbidden(self):reads.append(str(self));raise AssertionError('observation body before grant')
        with patch.object(Path,'read_bytes',forbidden):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('missing root grant admitted')
        assert not reads
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,HTTP=0,
            original_strict_result_unchanged=True,last_finite_not_latest_row=True,
            absent_not_provider_missing=True,full_windows=True,source_model_admission=False,
            predictor_admission=False,code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))})
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: finite-only projection synthetic; actual rows/model/HTTP0')

if __name__=='__main__':main()

"""Runnable two-worker synthetic bank; no real sockets/quotes or numeric source reads."""
from datetime import date,timedelta
from hashlib import sha256
import io,json,tempfile,zipfile
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
from unittest.mock import patch
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.synthetic import form,Response
from . import spec,schema,table
from .engine import run
from .http import Session
from .archive import BulkArchive,SourceNotAdmitted,IncompleteCollection


def carrier(series,ds,window_start,window_end):
    day=str(date.fromisoformat(ds[0])-timedelta(days=1))
    cells=['1.25' if str(date.fromisoformat(d)-timedelta(days=21))<=day else 'OPAQUE_OLD' for d in ds]
    header='observation_date,'+','.join(series+'_'+d.replace('-','') for d in ds)
    csv=header+'\n'+day+','+','.join(cells)+'\n'
    readme='Series ID: '+series+'\nFile Created: 2026-12-17\nOutput Format: Observations by Vintage Date, All Observations\nUnits\nPercent 2010-01-01 2014-04-16\nIndex 2014-04-17 Current\nFrequency\nDaily, Close 2010-01-01 Current\nVintage Dates Specified:\n----------\n'+'\n'.join(ds)+'\n----------\n'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',readme);z.writestr('vintages.csv',csv)
    return out.getvalue()


class Opener:
    def __init__(self,fail=False):self.fail=fail;self.count=0
    def open(self,request,timeout):
        self.count+=1;assert timeout==30
        if request.data is None:
            series=parse_qs(urlsplit(request.full_url).query)['seid'][0]
            html=form() if series=='VXVCLS' else form().replace(b'>Index</option>',b'>Levels</option>')
            response=Response(200,html,'text/html')
        else:
            if self.fail:raise TimeoutError('synthetic-only failure')
            p=parse_qs(request.data.decode(),keep_blank_values=True)
            assert p['form[file_type]']==['2'] and p['form[file_format]']==['csv']
            assert 'form[selected_vintage_dates][]' not in p
            ds=p['form[entered_vintage_dates]'][0].split();assert len(ds) in (3,128)
            s=parse_qs(urlsplit(request.full_url).query)['seid'][0]
            response=Response(200,carrier(s,ds,p['form[obs_start_date]'][0],p['form[obs_end_date]'][0]))
        response.url=request.full_url;return response


def main():
    from .finite_synthetic import main as finite_test
    finite_test()
    rows=spec.batches();assert len(rows)==28
    assert spec.TOTAL_CAP==2*spec.FORM_RESERVE+28*spec.BATCH_RESERVE
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)/'bank'
        def factory(s,store,stop):return Session(s,store,stop,Opener())
        result=run(root,rows,factory)
        assert result['transport_metadata_complete'] and result['http_attempts']==30
        assert result['carriers']==28 and result['derived_keys']==3334
        before=result['observed_body_bytes']
        try:run(root,rows,factory)
        except FileExistsError:pass
        else:raise AssertionError('no automatic reentry/orphan repeat')
        assert json.loads((root/'RUN_RESULT.json').read_text())['observed_body_bytes']==before
        archive=BulkArchive(root,rows)
        origin=str(date.fromisoformat(rows[0]['vintage_first'])+timedelta(days=2))
        try:archive.state(origin,'VIXCLS')
        except SourceNotAdmitted:pass
        else:raise AssertionError('source numeric gate')
        archive=BulkArchive(root,rows,numeric_source_authorized=True)
        state=archive.state(origin,'VIXCLS')
        unknown_origin=str(date.fromisoformat(rows[0]['vintage_last'])+timedelta(days=2))
        unknown=archive.state(unknown_origin,'VIXCLS')
        assert not unknown['known'] and unknown['status']=='NO_FINITE_IN_WINDOW'
        assert unknown['value'] is None
        assert state['known'] and state['value']==table.Decimal('1.25') and state['age_at_origin_days']-state['age_at_vintage_days']==2
        assert archive.audit_provenance(origin,'VIXCLS')['mode']=='DERIVED_BULK_SNAPSHOT'
        assert 'provenance' not in state and 'last_finite_date' not in state
        try:archive.state('2019-01-01','VIXCLS')
        except IncompleteCollection:pass
        else:raise AssertionError('out-of-grid cannot become old snapshot')
        try:archive.model_states([])
        except SourceNotAdmitted:pass
        else:raise AssertionError('model gate stays closed')
    with tempfile.TemporaryDirectory() as directory:
        result=run(Path(directory)/'bank',rows,lambda s,t,e:Session(s,t,e,Opener(fail=s=='VIXCLS')))
        assert not result['transport_metadata_complete'] and result['http_attempts']<=30
        assert not result['source_model_admission']
    # All future tokens are checked before ANY Decimal conversion.
    row=dict(rows[0]);ds=row['vintages'].split()
    body=carrier(row['series'],ds,row['obs_start'],row['obs_end']);meta=schema.metadata(body,row)
    values=schema.members(body);first=values[meta['data_member']].partition(b'\n')[0]
    text=first+b'\n'+ds[-1].encode()+b','+b','.join([b'BAD_FUTURE']*128)+b'\n'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for name,value in values.items():z.writestr(name,text if name==meta['data_member'] else value)
    bad=out.getvalue();badmeta=schema.metadata(bad,row)
    with patch.object(table,'Decimal',side_effect=AssertionError('Decimal must not run')) as convert:
        try:table.selected(bad,row,badmeta,ds[0],True)
        except AssertionError:pass
        else:raise AssertionError('future cell STOP')
        convert.assert_not_called()
    from .gates import finite
    fixture=dict(passed=True,series='VIXCLS',certificate='FINITE_STATE_EQUIVALENCE_LAST_KNOWN_FINITE_21D',
        vintages=['2014-06-07','2018-01-03'],bulk_window=['2014-05-17','2018-01-03'],
        network_requests=0,reference_windows=[dict(vintage=d) for d in ('2014-06-07','2018-01-03')])
    for key in ('exact_finite_date_sets','exact_decimal_values','full_reference_windows','future_cells_missing_tokens','selected_state_api_equal'):fixture[key]=True
    for key in ('raw_statuses_equated','outside_reference_numeric_cells_parsed','fill_performed','source_model_admission','predictor_admission','strict_grid_parity'):fixture[key]=False
    for key in ('zip_sha256','reference_bindings_sha256','code_digest'):fixture[key]='a'*64
    finite(fixture,'VIXCLS')
    for key in ('exact_finite_date_sets','selected_state_api_equal'):
        bad=dict(fixture);bad[key]=False
        try:finite(bad,'VIXCLS')
        except AssertionError:pass
        else:raise AssertionError('finite certificate guard')
    print('PASS: civil28carrier/two-worker/reservedbudget/no-reentry/3334DERIVED/stateAPI/failure/future-beforeDecimal; HTTP0')


if __name__=='__main__':main()

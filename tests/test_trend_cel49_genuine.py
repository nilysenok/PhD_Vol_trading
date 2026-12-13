"""One required genuine49 node, executable only after actual TRAIN/proof installation."""
import csv,hashlib,importlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from trend49.genuine49 import (ROOT,CEL_REL,BINDING_REL,sha,read_binding,prepare_candidate,candidate_modules,
                              decode_train_rate,decode_public_rate,decode_factual_rate)


def test_genuine49_fullcopy_open_svod_itog_and_check_without_ROOTwrites(tmp_path_factory,capsys):
    reads=[];binding,scope,origin=read_binding(ROOT,reads=reads)
    protected={str(ROOT/p):h for p,h in {**binding['files'],**scope['current_files'],**scope['protected383']}.items()}
    protected[str(ROOT/BINDING_REL)]=sha(ROOT/BINDING_REL)
    candidate=tmp_path_factory.mktemp('genuine49')/'ROOT'
    context=prepare_candidate(ROOT,candidate,binding,scope,reads=reads)
    assert context['signed_JSON_rewritten'] is False and context['native_generation'] is False
    assert all(sha(ROOT/p)==sha(candidate/p) for p in binding['files'])
    with candidate_modules(ROOT,candidate,binding,scope,reads) as modules:
        G=modules['cel_grid49'];RUN=modules['cel_run49'];PICK=modules['cel_select49']
        R=modules['cel_run'];V=modules['cel_vorota'];CEL=modules['cel']
        SV=modules['cel_svod'];IT3=modules['cel_itog3'];IT=modules['cel_itog'];IT2=modules['cel_itog2']
        assert R.CEL.resolve()==(candidate/CEL_REL).resolve()
        assert R.REESTR.resolve()==(candidate/CEL_REL/'reestr.csv').resolve()
        assert RUN.saved_paths49()['CEL'].resolve()==R.CEL.resolve()
        RUN.validate_saved_outcomes49(origin,origin['completed_names'],ledger_path=ROOT/CEL_REL/'attempts49.jsonl')
        # Existing reviewed composite48 transport is only for the historical48 COPY graph.
        # Signed49 JSON, its scientific manifest and native bytes stay identical.
        from trend_copy48 import prepare_copy48
        prepare_copy48(ROOT/CEL_REL,R.CEL)
        assert all(sha(ROOT/p)==sha(candidate/p) for p in binding['files'] if '49' in Path(p).name or '/attempt49_manifests/' in p)
        copied=json.loads((R.CEL/'outcomes49.json').read_text())
        RUN.validate_saved_outcomes49(copied,copied['completed_names'])
        registry=R.read_reestr_all();assert set(registry.loc[registry.krug==49,'name'])==set(copied['completed_names'])
        assert all(not (R.CEL/p['name']/'daily.parquet').exists() for p in copied['blocked_points'])
        for name in copied['completed_names']:RUN.validate_native49(*R.load_series(R.CEL/name/'daily.parquet'))
        selection=PICK.load_selection49(RUN.saved_paths49()['SELECTION49'])
        assert list(selection.name)==copied['completed_names']
        train=decode_train_rate(candidate/binding['train_rf']['path'])
        public=decode_public_rate(candidate/binding['public_rf']['path'])
        factual=decode_factual_rate(candidate/binding['factual_rf']['path'])
        # Approved input-provider seams only. No financial kernel/validator substitution.
        mp=pytest.MonkeyPatch()
        try:
            def train_rate(mode='razrabotka',*a,**kw):
                if mode!='razrabotka':raise AssertionError('no raw/MAIN rate fallback')
                return train.copy()
            mp.setattr(modules['cel_dannye'],'read_rate',train_rate)
            mp.setattr(modules['chest_lib'],'kr_diss',lambda:public.copy())
            def factual_rate():
                import inspect
                caller=inspect.currentframe().f_back
                if caller.f_code is not modules['chest_lib'].indicators.__code__ or pd.to_datetime(caller.f_locals['pos'].date).max()>pd.Timestamp('2025-12-31'):raise AssertionError('factual RF is only the existing bounded anchor branch')
                return factual.copy()
            mp.setattr(modules['chest_lib'],'kr_fact',factual_rate)
            opened={(r['s3'],r['s4']) for r in V.read_rows(R.CEL/'vorota.csv')}
            families=RUN.family_complete49(copied['completed_names'])
            free=next((p.name for p in G.dv_points() if families[p.fam.rstrip('0')]
                and p.name in copied['completed_names'] and (R.CEL/p.name/'daily.parquet').is_file()
                and (G.S3H,p.name) not in opened),None)
            if free is None:
                own={p.name for p in G.krug49()};passes=V.read_rows(R.CEL/'propuska.csv')
                assert not any(r.get('s4') in own for r in passes)
                before_gate=(R.CEL/'vorota.csv').read_bytes();called=[]
                def forbidden(*a,**kw):called.append(True);raise AssertionError('market reached without49 pass')
                with pytest.raises(SystemExit,match='нет в'):
                    V.open_pair(G.S3H,G.dv_points()[0].name,propusk=R.CEL/'propuska.csv',vorota=R.CEL/'vorota.csv',
                        outroot=R.CEL/'vorota',loader=forbidden,loader3=forbidden,kr=public)
                assert called==[] and (R.CEL/'vorota.csv').read_bytes()==before_gate
                last=int(V.read_rows(R.CEL/'vorota.csv')[-1]['num'])
                assert SV.cmd_svod(path=R.CEL/'svod49.md')['open']==last
                IT3.cmd_itog3(last,path=R.CEL/'itog49.md',journal=R.CEL/'ustoj.csv',now='2026-12-13 12:00:00')
            else:
                # Only test-workflow calculations on the established fabricated gate market.
                # This is not a new actual MAIN performance/opening or actual ROOT pass.
                from trend_gate_fixture3839 import integration_gate_market
                R9=modules['cel_run9'];DIV=modules['cel_div']
                def synthetic_bundle(mk,mode):
                    svod=pd.DataFrame([('AFLT',pd.Timestamp('2023-05-10'),8.,pd.Timestamp('2023-04-01'),1,1)],columns=DIV.COLS)
                    return R9.Bundle(mk,mode,svod=svod)
                result=[]
                for s3,s4 in ((G.S3H,free),(G.S3H[:-3]+'+exd',free[:-3]+'+exd')):
                    with (R.CEL/'propuska.csv').open('a',newline='') as handle:csv.writer(handle).writerow(['13.12.2026',s3,s4,'GENUINE49_COPY_WORKFLOW_ONLY'])
                    result.append(V.open_pair(s3,s4,propusk=R.CEL/'propuska.csv',vorota=R.CEL/'vorota.csv',
                        outroot=R.CEL/'vorota',loader=None,loader3=integration_gate_market,kr=public,bundle_factory=synthetic_bundle))
                assert SV.cmd_svod(path=R.CEL/'svod49.md')['open']==result[-1]['num']
                report=IT3.cmd_itog3(result[0]['num'],path=R.CEL/'itog49.md',journal=R.CEL/'ustoj.csv',now='2026-12-13 12:00:00')
                assert report['twin']==result[-1]['num']
            assert IT.check_itog()==[] and IT2.check_itog2()==[]
            CEL.cmd_check()
            assert capsys.readouterr().out.strip().endswith('OK')
        finally:mp.undo()
    assert {str(p):sha(p) for p in map(Path,protected)}==protected
    # IO events are reported as historical-derived/control reads, never zero-view claims.
    (candidate/'GENUINE49_READS.json').write_text(json.dumps(reads,sort_keys=True,indent=2)+'\n')

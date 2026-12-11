"""Prepared stdlib evidence validator; never imports or launches the full wrapper."""
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

PACKET=Path('/tmp/trend43_full_retry_prepare/amend_f155/packet')
MANIFEST_SHA='6e4f950ab3286c742380e0bdccddb51b03e540ab689853792f59468e83e2bef5'
WRAPPER_SHA='e501e2c217f230996585e8a0dbcef2bcfd63fe242960e5c22e72c83f49ef3ae6'
EXPECTED_OUTPUT=Path('/tmp/trend43_full_retry_three_phase')
PHASES=['serial_pereschet','shard1','shard2']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def canonical(rows):
    return sorted(json.dumps(r,sort_keys=True,ensure_ascii=False) for r in rows)


def attest(output,session,wrapper_exit_code,current_exceptions=()):
    assert wrapper_exit_code==0 and str(session)=='26829', 'actual root wrapper26829 terminal0 required'
    output=Path(output).resolve()
    assert output==EXPECTED_OUTPUT.resolve(), 'unexpected full retry output directory'
    manifest_path=PACKET/'MANIFEST.json'
    assert sha(manifest_path)==MANIFEST_SHA and sha(PACKET/'full_retry.py')==WRAPPER_SHA
    m=json.loads(manifest_path.read_text())
    root=Path(m['root'])
    assert m['phase_names']==PHASES
    assert m['expected_original_tests']==1816 and m['expected_existing_skips']==4
    assert len(m['protected'])==4386
    files=sorted(str(p.relative_to(root)) for p in (root/'tests').glob('test_trend_*.py'))
    specs=[m['serial_phase'],*m['shards']]
    assert len(specs)==3 and specs[0]['files']==['tests/test_trend_pereschet.py']
    assert [len(x['files']) for x in specs]==[1,41,41]
    assigned=[p for spec in specs for p in spec['files']]
    assert len(files)==83 and sorted(assigned)==files==m['all_files']
    assert len(set(assigned))==83
    terminal=json.loads((output/'TERMINAL.json').read_text())
    processes=json.loads((output/'PROCESS_TERMINALS.json').read_text())
    assert json.loads((output/'prelaunch.json').read_text())==m
    for data in (terminal,processes):
        assert data['phase_names']==PHASES and data['phase_status']==['finished']*3
        assert data['actual_returncodes']==[0,0,0], 'all three actual pytest exits must be0'
    assert terminal['commands']==processes['commands']
    assert terminal['manifest_sha256']==MANIFEST_SHA
    for key in ('success','complete_coverage','unique_caseids','junit_zero_failures_errors',
                'exact_expected_skip_cases','original_full_file_glob_exact',
                'source_data_tests_hashes_after_exact'):
        assert terminal[key] is True, 'full terminal condition failed: '+key
    assert terminal['failures']==terminal['errors']==0
    assert terminal['total_tests']==terminal['expected_tests']==1816 and terminal['skipped']==4
    assert terminal['integrity']=={'full_glob_files':83,'partition_disjoint_complete':True,
                                  'protected_files':4386,'doc_refresh_complete':True}
    allcases=[];suites=[];proof_paths=[manifest_path,PACKET/'full_retry.py',
        output/'TERMINAL.json',output/'PROCESS_TERMINALS.json',output/'prelaunch.json',
        output/'JOINED_HONEST.log']
    observed_modules=set()
    for i,(name,spec) in enumerate(zip(PHASES,specs)):
        folder=output/name
        cmd=processes['commands'][i]
        assert isinstance(cmd,list) and cmd[0]
        expected=['-m','pytest',*spec['files'],'-q','--durations=0',
                  '--junitxml='+str(folder/'junit.xml'),'--basetemp='+str(folder/'basetemp'),
                  '-o','cache_dir='+str(folder/'pytest_cache')]
        assert cmd[1:]==expected, 'phase command/deselection changed'
        tree=ET.parse(folder/'junit.xml');cases=list(tree.iter('testcase'))
        suite={'phase':name,'tests':len(cases),
               'failures':sum(e.find('failure') is not None for e in cases),
               'errors':sum(e.find('error') is not None for e in cases),
               'skipped':sum(e.find('skipped') is not None for e in cases)}
        suites.append(suite);allcases.extend(cases)
        modules={p[:-3].replace('/','.') for p in spec['files']}
        for case in cases:
            classname=case.get('classname','')
            matching=[p for p in modules if classname==p or classname.startswith(p+'.')]
            assert len(matching)==1, 'JUnit case outside assigned file partition'
            observed_modules.add(matching[0])
        proof_paths.extend((folder/'junit.xml',folder/'pytest.log'))
    ids=[(e.get('classname'),e.get('name')) for e in allcases]
    assert len(ids)==len(set(ids))==1816 and all(all(x for x in key) for key in ids)
    assert len(observed_modules)==83 and suites==terminal['suites']
    assert all(s['failures']==s['errors']==0 for s in suites)
    skips=[{'classname':e.get('classname'),'name':e.get('name'),
            'type':s.get('type'),'message':s.get('message')}
           for e in allcases for s in e.findall('skipped')]
    assert len(skips)==4 and canonical(skips)==canonical(m['expected_skip_cases'])
    assert canonical(skips)==canonical(terminal['observed_skip_cases'])
    assert sha(m['doc_refresh']['path'])==m['doc_refresh']['after_sha256']
    for path,h in m['harness'].items():assert sha(path)==h, 'full harness pin changed: '+path
    for key,value in m['frozen_env'].items():assert os.environ.get(key)==value
    for path,expected in m['raw_input_stats'].items():
        st=Path(path).stat()
        actual={'size':st.st_size,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns,
                'inode':st.st_ino,'device':st.st_dev}
        assert actual==expected, 'raw input stat drift'
    exemptions=set(map(str,current_exceptions))
    bad=[p for p,h in m['protected'].items() if p not in exemptions and sha(p)!=h]
    assert not bad, 'full protected snapshot changed: '+str(bad)
    proof_hashes={str(p):sha(p) for p in proof_paths}
    failed_log=Path('/tmp/trend43_full_pytest.log')
    failed_diag=json.loads((PACKET.parent.parent/'DIAGNOSTIC.json').read_text())
    assert sha(failed_log)==failed_diag['full_log_sha256']
    proof_hashes[str(failed_log)]=sha(failed_log)
    return {'kind':'three-phase full retry, not one pytest process',
            'actual_wrapper_session_supplied_by_parent':str(session),
            'actual_wrapper_exit_code_supplied_by_parent':wrapper_exit_code,
            'manifest_sha256':MANIFEST_SHA,'wrapper_sha256':WRAPPER_SHA,
            'three_actual_returncodes':[0,0,0],'original_files':83,'unique_junit_cases':1816,
            'exact_existing_skips':skips,'failures':0,'errors':0,
            'protected_count':4386,'current_pin_exceptions':sorted(exemptions),
            'proof_file_sha256':proof_hashes,
            'failed_original_full':{'session':53691,'actual_exit_code':1,
                'passed':1811,'failed':1,'skipped':4,'accepted_as_full_success':False,
                'log':'/tmp/trend43_full_pytest.log'}},m

"""Only after both R archives exist, reconcile each replication with its fixed C118 side."""
import json
import pandas as pd
from c104_artifacts import file_sha, within, verify_table, canonical
from c128_provenance import ROOT

PINS = {
    'author': ('553cf12a638f733902ec504ddeb24f78c9ac22b370051939c70c4963e5beabef',
               'd0df594aff735bae6d267fb4cf7a07c3e177beef42b80606af0e286fd2be5802'),
    'independent': ('f609d01baa8e371a23f10ea6257762427cd401840ef7a86a43b35c8020733dd3',
                    '4ed938f85d41ec038dcc82cfc091fdefdacbb599f930038dc168d9aeeb4c80f3')
}


def compare_reference(root, manifests, compare_metrics):
    current = json.loads((root/'provenance.json').read_text())['provenance']
    if 'authorization' not in current and current.get('synthetic') is True:
        return 'synthetic'
    role = current['role']
    past = ROOT/f'data/run/diap_c118_{role}_01/selected'
    files = [past/k for k in ('provenance.json','lifecycle.jsonl')]
    if tuple(map(file_sha,files))!=PINS[role]:
        raise ValueError('C118 reference changed')
    old = json.loads(files[0].read_text())['provenance']
    if old['role']!=role or canonical(current['control_descriptors'])!=canonical(old['control_descriptors']):
        raise ValueError('C118 control mismatch')
    found = set()
    for line in files[1].read_text().splitlines():
        event = json.loads(line)
        if event['status']!='SUCCESS' or event['name'] not in ('C118:S5-1','C118:S6-1'):
            continue
        path = within(past,event['manifest'])
        if file_sha(path)!=event['manifest_sha256']:
            raise ValueError('C118 changed manifest')
        a = json.loads(path.read_text())['views']['primary']
        strategy = event['strategy']
        b = manifests['C128:REF118-'+strategy]['views']['primary']
        expected = {k:v for k,v in a['metrics'].items() if k!='primary_screen'}
        compare_metrics(expected,b['metrics'],'REF118/'+strategy)
        for key in ('positions','dni','trades','rate','best5_selected','best5_ranking','best5_reduced_days'):
            before = verify_table(past,a['artifacts'][key])
            after = verify_table(root,b['artifacts'][key])
            pd.testing.assert_frame_equal(before,after,check_exact=key=='positions',rtol=0.,atol=2e-12)
        found.add(strategy)
    if found!={'S5','S6'}:
        raise ValueError('Missing reference books')
    return 'PASS'

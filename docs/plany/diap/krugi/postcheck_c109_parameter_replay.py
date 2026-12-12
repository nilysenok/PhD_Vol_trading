"""Generated rich saved-fixture republication only; never reads actual R output."""
import copy
import json
from pathlib import Path
import pandas as pd
import c104_artifacts as artifacts
from c109_independent_archive import archive
from c109_independent_fixtures import lifecycle_provenance
from postcheck_c109_parameter_fixtures import source_maps


def generated_records(root):
    root=Path(root).resolve()
    provenance=json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('synthetic') is not True:
        raise PermissionError('Replay accepts generated fixtures only, never actual OUT')
    artifacts.verify(root)
    events=[json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()]
    return {e['name']:json.loads((root/e['manifest']).read_text()) for e in events if e['status']=='SUCCESS'}


def callback(root,manifest,float_parameter):
    def saved():
        views={}
        for key,source in manifest['views'].items():
            tables={k:artifacts.verify_table(root,r) for k,r in source['artifacts'].items()}
            if float_parameter and key=='primary':
                # Deliberate generated evidence mutation, not a financial recalculation.
                tables['campaigns']=tables['campaigns'].copy()
                tables['campaigns']['parameter']=150000.
            views[key]=dict(tables=tables,metadata=copy.deepcopy(source['metadata']),
                saved_metrics=source['metrics'])
        return dict(views=views)
    return saved


def replay_generated_pair(source_pair,target):
    import c109_independent_stage as own
    import c109_stage as author
    target=Path(target);target.mkdir();native=source_maps()
    auth=dict(parent_go='GENERATED_CONTEXT_ONLY',synthetic=dict(native,status='PASS',synthetic_guard_fixture=True))
    provenance=dict(lifecycle_provenance(),**native,generated_context_authorization=auth)
    outputs={}
    for role,runner in (('independent',own),('author',author)):
        root=Path(source_pair[role]);records=generated_records(root)
        functions={name:callback(root,m,role=='author' and name in ('S5-3','S6-3')) for name,m in records.items()}
        def score(result,strategy):return {k:v['saved_metrics'] for k,v in result['views'].items()}
        out=target/role;outputs[role]=out
        runner.run_stage(out,functions,provenance,role=role,scorer=score,
            archive=lambda store:archive(store,provenance,auth))
    return outputs,native['environment']

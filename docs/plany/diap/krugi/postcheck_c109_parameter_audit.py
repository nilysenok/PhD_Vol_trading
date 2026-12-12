"""Full outer/leaf saved audits on one certified logical view; no strategy calls."""
import json
import hashlib
from pathlib import Path
import c104_artifacts as artifacts
from c104_reproduce import verify_production as generic_inventory
import c109_independent_stage as own
import c109_saved as author
from c109_spec import parameter_for
from postcheck_c109_parameter_view import canonical_view,frame_hash


def load_view(root,view):
    return {key:artifacts.verify_table(root,record) for key,record in view['artifacts'].items()}


def logical_view(root,view,name,role,context):
    tables=load_view(root,view)
    if name.startswith('control_'):return tables,None
    bindings=dict(original_integrity_verified=True,context_sha256=context['context_sha256'],
        artifact_records=view['artifacts'],manifest_binding=dict(view_sha256=
            hashlib.sha256(artifacts.canonical(view).encode()).hexdigest()))
    return canonical_view(tables,view['metadata'],name,role,'primary',bindings,parameter_for)


def inventory(context,role):
    record=context['roles'][role];out=Path(record['out']);root=Path(record['root'])
    artifacts.verify(out)
    checked=artifacts.verify(root);generic_inventory(root,checked)
    provenance=json.loads((root/'provenance.json').read_text())['provenance']
    own._input_boundary(provenance,root)
    result=json.loads((root/'result.json').read_text())
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    success=[e for e in events if e['status']=='SUCCESS']
    if [e['name'] for e in success]!=list(own.ORDER) or checked['attempts']!=8 or checked['saved_money_views']!=14:
        raise ValueError('Outer exact8/14 callback/order inventory differs')
    if result.get('role')!=role or set(result['names'])!=set(own.NAMES):
        raise ValueError('Outer role/centres differ')
    actions=author.source_proof(root,provenance,events,provenance.get('synthetic') is not True)
    return root,provenance,result,success,actions


def _outer_view(root,view,name,key,provenance,actions,tables):
    candidate=name in own.NAMES
    if not (own.REQUIRED if candidate else own.MONEY).issubset(tables):
        raise ValueError('Outer semantic/money evidence missing')
    metadata=view.get('metadata',{})
    own._selected_inputs(tables,metadata)
    strategy=name[:2] if candidate else name[-2:]
    own.verify_money(tables,view['metrics'],strategy,metadata,candidate)
    author.money_auxiliary(tables,view['metrics'])
    if actions is not None:
        expected=author.BASE_VERSION if key in ('original_unmasked_standard','original_cut_standard') else author.VIEW
        author.verify_rate_view(root,view,expected,provenance,actions)
        route='original' if key.startswith('original_') else 'standard' if key=='normalized_cut_standard' else 'full'
        if artifacts.canonical(metadata['input_arrays'])!=artifacts.canonical(provenance['input_arrays'][route]):
            raise ValueError('Outer selected input route proof differs')


def _candidate(tables,view,name,real,cache,result):
    metadata=view['metadata'];years=metadata.get('policy_years')
    if years is None or (real and years!=list(author.R_YEARS)):
        raise ValueError('Outer seven policy years absent/differ')
    from c109_independent_saved import verify_candidate
    report=verify_candidate(tables,name,policy_years=years,source_end='2021-12-30' if real else None)
    author.input_arrays(tables,view,real);author.clock_inventory(tables)
    author.verify_features(tables,view,cache);author.verify_teacher(tables,name)
    bundles=author.verify_schedule(tables,name,years,metadata['parameter'],metadata['ablation'])
    forecasts=author.verify_predictions(tables,bundles,name,metadata['parameter'],metadata['ablation'])
    author.verify_actions(tables,forecasts)
    counters=dict(bundle_states=len(bundles),head_states=sum(len(b['models']) for b in bundles),
        bundle_requests=sum(b['reason']!='not_requested' for b in bundles),
        model_requests=sum(len(b['models']) for b in bundles if b['reason']!='not_requested'),
        actual_trained_heads=sum(m is not None for b in bundles for m in b['models'].values()))
    if any(metadata.get(k)!=v or report[k]!=v for k,v in counters.items()):
        raise ValueError('Outer request/state/head metadata differs')
    control=result['controls'][name[:2]]['views'][own.VIEWS[-1]]['metrics']
    if result['centres'][name]['primary_screen']!=own.primary(view['metrics'],control,name[:2]):
        raise ValueError('Outer saved primary condition differs')


def audit_role(context,role):
    root,provenance,result,events,actions=inventory(context,role)
    certificates=[];views=0;strict_failures=[];cache={}
    for event in events:
        name=event['name'];manifest=json.loads((root/event['manifest']).read_text())
        expected=set(own.VIEWS) if name.startswith('control_') else {'primary'}
        if set(manifest['views'])!=expected:raise ValueError('Outer fixed views differ')
        for key,view in manifest['views'].items():
            raw=load_view(root,view)
            unchanged_hashes={k:frame_hash(v) for k,v in raw.items()}
            if name in own.NAMES:
                from c109_independent_saved import _integer_schema
                try:_integer_schema(raw)
                except ValueError as error:
                    strict_failures.append(dict(name=name,view=key,error=str(error)))
                bindings=dict(original_integrity_verified=True,context_sha256=context['context_sha256'],
                    artifact_records=view['artifacts'],manifest_binding=dict(path=event['manifest'],sha256=event['manifest_sha256']))
                tables,certificate=canonical_view(raw,view['metadata'],name,role,key,bindings,parameter_for)
            else:tables,certificate=raw,None
            _outer_view(root,view,name,key,provenance,actions,tables)
            if name in own.NAMES:_candidate(tables,view,name,actions is not None,cache,result)
            if {k:frame_hash(v) for k,v in raw.items()}!=unchanged_hashes:
                raise ValueError('Semantic audit mutated original in-memory evidence')
            if certificate is not None:certificates.append(certificate)
            views+=1
    if views!=14:raise ValueError('Outer omitted money view')
    return dict(role=role,status='CANONICAL_CONTENT_PASS',callbacks=8,views=views,
        original_strict_failures=strict_failures,certificates=certificates)

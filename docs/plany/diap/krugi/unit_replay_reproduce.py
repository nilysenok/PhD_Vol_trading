"""Fixed18 replay. --prepare reads code/descriptors only, never OHLCV.

Historical --run is authorized only after frozen descriptor commit,
independent synthetic PASS and explicit parent permission. No --check rerun.
"""
import argparse
import ast
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import uuid

from unit_replay_contract import ROOT,BASE,DESCRIPTORS,VIEW,build,load,encoded,sha


def freeze():
    """One exclusive initial descriptor artifact; not a strategy evaluation."""
    contract = build()
    with DESCRIPTORS.open('x') as stream:
        sections = []
        for key,value in contract.items():
            if key=='centres':
                rows = ',\n'.join('    '+json.dumps(d,ensure_ascii=False,sort_keys=True)
                    for d in value)
                sections.append('  "centres": [\n'+rows+'\n  ]')
            else:
                sections.append('  '+json.dumps(key)+': '+json.dumps(value,ensure_ascii=False,sort_keys=True))
        stream.write('{\n'+',\n'.join(sections)+'\n}\n')
    return prepare()


def prepare():
    contract = load()
    check_source_limits()
    print(json.dumps(dict(status='PREPARE PASS',centres=len(contract['centres']),
        distinct_ids=len(set(d['id'] for d in contract['centres'])),
        source_files=len(contract['source_sha256']),historical_calls=0,
        descriptor_sha256=contract['descriptor_sha256'],view=contract['view']),sort_keys=True))
    return contract


def check_source_limits():
    for name in ('adapter','contract','io','reproduce'):
        path = BASE/f'unit_replay_{name}.py'
        source = path.read_text()
        tree = ast.parse(source)
        compile(source,str(path),'exec')
        functions = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)]
        if len(source.splitlines())>500 or any(n.end_lineno-n.lineno+1>60 for n in functions):
            raise ValueError(f'Code/function line limit: {path}')


def committed_descriptor():
    relative = str(DESCRIPTORS.relative_to(ROOT))
    expected = subprocess.check_output(['git','show',f'HEAD:{relative}'],cwd=ROOT)
    if expected!=DESCRIPTORS.read_bytes():
        raise ValueError('Frozen JSON must be committed before market access')


def verify_artifacts(out):
    out = Path(out)
    result = json.loads((out/'result.json').read_text())
    for relative,expected in result['artifact_sha256'].items():
        if sha(out/relative)!=expected:
            raise ValueError(f'Artifact changed: {relative}')
    for folder in result['evaluations'].values():
        manifest_path = out/folder/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for relative,expected in manifest['artifacts'].items():
            if sha(manifest_path.parent/relative)!=expected:
                raise ValueError(f'Evaluation artifact changed: {relative}')
    print(f'ARTIFACT PASS: {len(result["evaluations"])} evaluations; no historical computation')
    return result


def evaluate_call(name,strategy,callback,market,out,run_id,provenance_sha,cel):
    from unit_replay_io import evaluate
    value = evaluate(name,callback,market,strategy,out,cel,out/'outcomes.jsonl',run_id,provenance_sha)
    manifest_path = out/name.replace(':','_')/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    value['attempt_id'] = manifest['attempt_id']
    return value


def make_report(result,out):
    lines = ['# Fixed replay18: normalized real2015 STANDARD','',
        'Диагностика fixed rules; OOS и 39 открытий не меняются.',
        'Разница с raw reference включает units и real-start.',
        'Первичный проход не разрешает V или новую сетку.','',
        'Дни, экспозиция и доходность — проценты; сделки — в год.',
        '```','ID             Шарп   доход   прос   дни   эксп сделки']
    all_rows = {**{f'control:{s}':m for s,m in result['controls'].items()},**result['centres']}
    for name,m in all_rows.items():
        lines.append(f'{name:12} {m["sharpe_ew"]:6.2f} {m["dohodnost_pct"]:7.2f}'
            f' {m["prosadka_pct"]:6.2f} {m["dolya_pribylnyh_dnej_pct"]:5.1f}'
            f' {m["ekspoziciya_pct"]:5.1f} {m["sdelok_vhodov_v_god"]:6.1f}')
    lines += ['```','','```','ID              без5%   мера%  первичный допуск']
    for name,m in result['centres'].items():
        passed = result['primary'][name]['passed']
        lines.append(f'{name:12} {m["without_best5"]:8.2f} {100*m["mera"]:7.1f} {str(passed):>8}')
    lines += ['```','','Все 18 центров и два контроля посчитаны.']
    text = '\n'.join(lines)+'\n'
    in_table = False
    for line in lines:
        if line=='```':
            in_table = not in_table
        elif in_table and len(line)>60:
            raise ValueError('Report table wider than60')
    with (out/'report.md').open('x') as stream:
        stream.write(text)


def run(out,cel):
    """Historical entrypoint; never called by prepare/import/synthetic fixture."""
    from unit_replay_adapter import central,control
    from unit_replay_io import load_market,durable_json,code_fingerprints
    from c100_reproduce import primary
    contract = load()
    committed_descriptor()
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    run_id = uuid.uuid4().hex
    market,inputs = load_market()
    provenance = dict(view=VIEW,run_id=run_id,selected_inputs_sha256=inputs,
        code_sha256=code_fingerprints(),descriptor_file_sha256=sha(DESCRIPTORS),
        goal_csv=contract['goal_csv'],
        versions={name:version(name) for name in ('numpy','pandas','pyarrow','numba')},
        serialization='schema/index + pandas hash_pandas_object ordered uint64 little-endian')
    provenance_sha = hashlib.sha256(encoded(provenance)).hexdigest()
    durable_json(out/'inputs.json',provenance)
    result = dict(view=VIEW,run_id=run_id,provenance_sha256=provenance_sha,
        raw_reference=contract['raw_reference'],
        controls={},centres={},primary={},evaluations={})
    for strategy,description in contract['controls'].items():
        name = f'control:{strategy}'
        callback = lambda s=strategy,d=description: control(market,s,d)
        result['controls'][strategy] = evaluate_call(name,strategy,callback,market,
            out,run_id,provenance_sha,cel)
        result['evaluations'][name] = name.replace(':','_')
    for descriptor in contract['centres']:
        name,strategy = descriptor['id'],descriptor['strategy']
        callback = lambda d=descriptor: central(market,d)
        result['centres'][name] = evaluate_call(name,strategy,callback,market,
            out,run_id,provenance_sha,cel)
        result['evaluations'][name] = name.replace(':','_')
        result['primary'][name] = primary(result['centres'][name],result['controls'][strategy],strategy)
    make_report(result,out)
    result['artifact_sha256'] = {str(p.relative_to(out)):sha(p)
        for p in sorted(out.rglob('*')) if p.is_file()}
    durable_json(out/'result.json',result)
    verify_artifacts(out)
    print(out/'result.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--freeze',action='store_true')
    mode.add_argument('--verify-artifacts',type=Path)
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.prepare:
        prepare()
    elif args.verify_artifacts:
        verify_artifacts(args.verify_artifacts)
    elif args.out is None:
        parser.error('--run requires a new --out directory')
    else:
        run(args.out,BASE.parent/'cel')


if __name__=='__main__':
    main()

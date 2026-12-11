"""Text/AST-only contract evidence. Never imports or executes runtime43."""
import ast,hashlib,json,sys
from pathlib import Path
BASE=Path('/tmp/trend43_runtime')
text={n:(BASE/n).read_text() for n in ('runner.py','runtime_body.py','RUNTIME43.md')}
trees={n:ast.parse(text[n]) for n in ('runner.py','runtime_body.py')}
m=json.loads((BASE/'MANIFEST.json').read_text())
src=m['source43_patch_sha256']
assert src=='e98021cbf672bf2154f6309dfcbf9dbd6b1c37adf4eff505407061fd0d2c9739'
for n in text:
    actual=hashlib.sha256((BASE/n).read_bytes()).hexdigest()
    assert m['frozen'][str(BASE/n)]==actual,n
r,b=text['runner.py'],text['runtime_body.py']


def branch(stage):
    for node in trees['runtime_body.py'].body:
        if isinstance(node,ast.If) and ast.unparse(node.test)==f"stage == '{stage}'":
            return node
    raise AssertionError('missing stage '+stage)


def calls(node):
    return [ast.unparse(x.func) for x in ast.walk(node) if isinstance(x,ast.Call)]


def g1():
    assert 'add_mutually_exclusive_group()' in r
    for flag in ('--smoke-only','--controls-only','--run24'):assert flag in r
    assert "if stage is None:raise SystemExit" in r
    assert r.index('if not a.go:')<r.index('exec(compile(')
    assert "'stage':stage,'stage_base':str(base)" in r


def g2():
    for term in ("acceptance.get('authorized_stage')!=stage",
                 "acceptance.get('accepted_old_unit_contract') is not True","prior.get('completed') is not True",
                 "prior.get('frozen_before_after_exact') is not True","prior.get('runtime_manifest_sha256')!=a.manifest_sha"):
        assert term in r
    assert r.index('Parent provenance evidence/authority missing')<r.index('exec(compile(')
    assert "required='smoke' if stage=='controls' else 'controls'" in r
    assert "if not a.go:" in r and "if stage is None:raise SystemExit" in r
    assert r.index('if not a.go:')<r.index('exec(compile(')


def g3():
    for term in ('Sub-microsecond upper bound rejected','bound<=datetime(2021,12,31)',
                 'for branch in branches:','Unbounded Arrow DNF branch','bound.tzinfo is not None'):
        assert term in r
    assert b.index("allow_filters(kw.get('filters'))")<b.index('frame=real_read(')
    for term in ("if 'vorota' in p.parts:","D.gate=no_gate",'precount_bounded_frames',"pd.Timestamp('2021-12-31')"):
        assert term in b


def g4():
    for term in ('sys.addaudithook(audit)','sys.dont_write_bytecode=True','if p!=BASE and BASE not in p.parents:',
                 'if p in sealed:','pq.write_table=guarded_write','sealed.add(dest.resolve())','stable_stat(p)!=stat_before'):
        assert term in b
    assert 'st_atime' not in b
    assert 'input_stats(manifest)' in r and 'frozen(manifest)' in r
    assert 'eb08972f86fd68caab2544a6654b912c01d177b850f63e0911e4994628f73175' in b


def g5():
    node=branch('smoke');c=calls(node)
    assert 'R13.wides13' in c and 'G.dv_points' in c
    for prohibited in ('CMD.measure_control','CMD.verify_control','RUN.run_krug43','CMD.append43'):
        assert prohibited not in c
    smoke=ast.unparse(node)
    for term in ('if t == ticker','REF.reference_of(smoke.mk) is reference','for w in (wc, wn)',
                 'np.isfinite(w.G).all()','np.isfinite(w.P).all()'):
        assert term in smoke
    assert "assert reference.present.shape==(len(mk.cal['D']),17)" in b


def g6():
    c=calls(branch('controls'));assert 'R13.wides13' in c and 'R.load_series' in c
    assert 'RUN.run_krug43' not in c and 'CMD.append43' not in c
    names=next(x for x in trees['runtime_body.py'].body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='control_names' for t in x.targets))
    assert len(names.value.elts)==6
    for term in ("('P','G','C','E','M')",'a.scale==b.scale','zip(got,saved)'):assert term in b


def g7():
    c=calls(branch('run24'));assert c.count('RUN.run_krug43')==1 and c.count('CMD.append43')==1
    assert calls(trees['runtime_body.py']).count('CMD.append43')==1
    for term in ("==2553",'.startswith(snapshot)','G.krug43()','DOC.PICK.select43(selection)'):assert term in b
    assert "if stage!='smoke':" in b and "control=None" in b


def g8():
    assert 'prior_receipt_sha' in r and 'sha(a.unit_acceptance)!=a.unit_acceptance_sha' in r
    assert 'full17' in text['RUNTIME43.md'] and 'STOP' in text['RUNTIME43.md']
    assert m['precount_result_sha256']=='a506c35114ead4aa07c8bc9a20d9ce8e35ad3f9fa77f288709816b281a13913d'
    overlay=Path('/tmp/trend43_impl')
    files=json.loads((overlay/'FILES.json').read_text());assert len(files)==12
    for item in files:
        assert hashlib.sha256((overlay/item['path']).read_bytes()).hexdigest()==item['sha256']
    assert hashlib.sha256((overlay/'implementation.patch').read_bytes()).hexdigest()==src


checks={f'G{i}':globals()[f'g{i}'] for i in range(1,9)}
for key in ([sys.argv[1]] if len(sys.argv)>1 else list(checks)):
    checks[key]();print(key+' STATIC PASS; runtime/model/data execution NOT performed')

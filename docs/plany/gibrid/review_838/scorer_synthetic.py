"""Pure/fake scorer838 pre-read gates and checker schema compatibility."""
from pathlib import Path
from unittest.mock import patch
import sys,tempfile,json,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import evaluate838 as main,input838
class GateStop(Exception):pass
def stop(*args,**kwargs):raise GateStop
def forbidden(*args,**kwargs):raise AssertionError('current reader before gate')
with patch.object(input838,'guard',stop),patch.object(main,'source',forbidden),patch.object(main.np,'load',forbidden):
    try:main.run(False)
    except GateStop:pass
    else:raise AssertionError('source gate omitted')
with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary);out=root/'quality';out.mkdir();(out/'ledger.csv').write_text('existing')
    for name,value in [('early_837/manifest.json',{}),('review_837/validation.json',{'artifacts':[]})]:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    with patch.object(input838,'guard',lambda **kwargs:None),patch.object(input838,'frozen',lambda path:None),patch.multiple(main,ROOT=root,OUT=out),patch.object(main,'source',forbidden),patch.object(main.np,'load',forbidden):
        try:main.run(False)
        except AssertionError as error:assert 'existing quality CSV' in str(error)
        else:raise AssertionError('existing CSV did not stop before current reader')
tree=ast.parse(Path(__file__).with_name('quality.py').read_text())
constants={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('FINAL','REFS')}
assert constants['FINAL']==main.RULES and set(constants['REFS'])==set(main.REFS)
assert len(constants['REFS'])==11 and 'V837' in constants['REFS']
# Every canonical early828 NPZ freezes in the artifact loop before any current reader.
parsed=ast.parse(Path(main.__file__).read_text());run=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='run')
freeze=[n for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='frozen' and len(n.args)==1 and isinstance(n.args[0],ast.Name) and n.args[0].id=='canonical']
assert len(freeze)==1
readers=[n for n in ast.walk(run) if isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id=='source') or (isinstance(n.func,ast.Attribute) and n.func.attr=='load'))]
assert readers and all(freeze[0].lineno<n.lineno for n in readers)
loop=next(n for n in run.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='artifact')
assert any(n is freeze[0] for n in ast.walk(loop))
assert 'evaluate_' in ast.unparse(loop) and 'early_828' in ast.unparse(loop)
main.self_test()
print('PASS fake scorer gate/old-output before readers and independent checker rules/refs match')

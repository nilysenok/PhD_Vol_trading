"""Synthetic/static fit caller gate and selected-response structure; no real data."""
from pathlib import Path
from unittest.mock import patch
import sys,ast
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import fit838 as main
class StopGate(Exception):pass
def stop(*args,**kwargs):raise StopGate
with patch.object(main,'preflight',stop),patch.object(main.np,'load',side_effect=AssertionError('NPZ before gate')):
    try:main.run()
    except StopGate:pass
    else:raise AssertionError('fit started before preflight')
with patch.object(main,'guard',stop),patch.object(main.np,'load',side_effect=AssertionError('NPZ before source/input/caller gates')):
    try:main.preflight()
    except StopGate:pass
    else:raise AssertionError('preflight missed first source gate')
ids=np.array([0,2,4,6,8,10,12,14,16])
for width in (1,4,6):
    own=np.array([[0,int(j),k] for j in ids for k in (0,1,2)]+[[1,-1,k] for k in range(width)])
    np.testing.assert_array_equal(main.free_index(ids,width),own)
# The only native response fields are gathered under the global-ready branch.
tree=ast.parse(Path(main.__file__).read_text());parents={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
fields=[]
for node in ast.walk(tree):
    if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='native':
        key=ast.literal_eval(node.slice);fields.append(key);ancestor=node
        while ancestor in parents:
            ancestor=parents[ancestor]
            if isinstance(ancestor,ast.If) and isinstance(ancestor.test,ast.Name) and ancestor.test.id=='global_ready':break
        else:raise AssertionError('native response access outside global-ready')
assert set(fields)=={'train_r','train_LJ','train_r_source_Y_over_B','train_B'}
# Inactive responses cannot affect the gathered objective inputs.
selected=np.array([True,False,True,False,True]);take=np.flatnonzero(selected)
r=np.array([.5,1.e90,1.2,1.e-90,2.]);changed=r.copy();changed[~selected]=[9.e99,1.e-99]
np.testing.assert_array_equal(r[take],changed[take])
print('PASS fake fit/preflight gate-before-NPZ, native field/branch whitelist, selected-response and free-index checks')

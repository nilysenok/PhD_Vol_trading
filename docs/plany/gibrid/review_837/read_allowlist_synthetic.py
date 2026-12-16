"""AST-only native read allowlist and metadata summary tests."""
from pathlib import Path
import ast,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
source=ROOT/'models_v2/gl3v/gibrid/screen837.py'
tree=ast.parse(source.read_text());scope={'np':np}
nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('native_paths','input_summary')]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
with tempfile.TemporaryDirectory() as folder:
    directory=Path(folder)
    for tag,year in [('full',2016),('T2019',2018)]:
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for block in blocks:
            for h in (1,5,22):(directory/f'{tag}_{block}_{h}.npz').write_bytes(b'NO NPZ DATA')
    assert len(scope['native_paths'](directory))==54
    extra=directory/'CLOSED_2019_22.npz';extra.write_bytes(b'UNREADABLE')
    try:scope['native_paths'](directory)
    except AssertionError:pass
    else:raise AssertionError('extra closed filename accepted')
    extra.unlink();(directory/'full_2016_1.npz').unlink()
    try:scope['native_paths'](directory)
    except AssertionError:pass
    else:raise AssertionError('missing dev filename accepted')
c=np.arange(60.).reshape(20,3)/60;q=c[:,:2].copy()
s=scope['input_summary'](q,c);assert s['q_residual_max']<1.e-12
empty=scope['input_summary'](np.empty((0,2)),np.empty((0,3)));assert empty['rank_c']==0
print('PASS AST native54 before reads / extra closed / missing / metadata residual / empty')

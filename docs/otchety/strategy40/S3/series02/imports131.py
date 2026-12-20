"""Check the frozen local dependency graph and dry dispatch, with every market read disabled."""
import ast
import json
from pathlib import Path
import hashlib
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def dependencies():
    pins = json.loads((HERE/'log131.jsonl').read_text().splitlines()[0])['files']
    files = {Path(key).stem:key for key in pins if key.endswith('.py')}
    queue = ['s3hold','rules131','peer131']
    seen = set()
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        if name=='s3pairs':
            raise ValueError('s3pairs in graph')
        key = files[name]
        code = (HERE/key).read_bytes()
        if hashlib.sha256(code).hexdigest()!=pins[key]:
            raise ValueError(name)
        seen.add(name)
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Import):
                queue.extend(a.name for a in node.names if a.name in files)
            if isinstance(node,ast.ImportFrom) and node.module in files:
                queue.append(node.module)
            if isinstance(node,ast.Call):
                fn = ast.unparse(node.func)
                if fn.endswith('import_module') or fn in ('__import__','eval','exec'):
                    print(name,ast.unparse(node))
    print(len(seen),'local modules',sorted(seen))


class Forbidden:
    @staticmethod
    def find_spec(fullname,path=None,target=None):
        if 's3pairs' in fullname:
            raise ValueError('forbidden import')


def dry():
    assert not any('s3pairs' in name for name in sys.modules)
    sys.meta_path.insert(0,Forbidden)
    with patch.object(pd,'read_parquet',side_effect=AssertionError('parquet')), \
         patch.object(pd,'read_csv',side_effect=AssertionError('csv')):
        import s3hold as run
        o = np.ones((90,17))
        r = np.zeros_like(o,bool)
        r[9:,:3] = True
        g = dict(o=o,c=o,k=r,right=r,month=np.zeros(90,int))
        def dummy(n,attempt):
            assert n==131 and attempt=='01'
            assert run.s.series.signals==run.signals
            signals = run.s.series.signals(g,n)
            assert set(signals)=={'A','B','C','H','G','J','K0','K1'}
        with patch.object(run.s.series,'main',dummy):
            run.s.main(131,'01',run.setup)
    assert not any('s3pairs' in name for name in sys.modules)
    print('dry synthetic dispatch OK')


if __name__=='__main__':
    assert __debug__
    dependencies()
    dry()

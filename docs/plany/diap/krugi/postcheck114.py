"""One-off saved-only C114 postcheck. Restore object boxes for five boolean arrays."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import c104_artifacts as artifacts
from c114_compare import compare_saved
from c114_provenance import ROOT, proof_guard

STATE = Path(__file__).resolve().parent.parent/'state'
BIND = 'b96a6d75a66f3f805c83d4212a4e6b86708d9f598826960a92a249c1a8b1f660'
COLUMNS = 'ticker source_id bar decision_time action selected reason'.split()


def require(ok, label):
    if not ok:
        raise ValueError('C114 publication: '+label)


def boxed(path, record):
    """Same bits and order. The original manifest requests Python bool in object."""
    require(path.name=='decisions.parquet' and artifacts.file_sha(path)==record['sha256'],'digest')
    table = pq.read_table(path)
    col = table.column('selected')
    require(table.column_names==record['columns']==COLUMNS and table.num_rows==record['rows']>0,'shape')
    require(col.type==pa.bool_() and col.null_count==0,'physical boolean')
    metadata = json.loads(table.schema.metadata[b'pandas'])['columns']
    require([item['name'] for item in metadata]==COLUMNS,'pandas names')
    require([item['numpy_type'] for item in metadata]==record['dtypes'] and
            metadata[5]['numpy_type']=='object' and metadata[5]['pandas_type']=='bool','publisher type')
    frame = pd.read_parquet(path)
    require(str(frame.selected.dtype)=='bool' and frame.selected.tolist()==col.to_pylist(),'reader')
    before = frame.selected.to_numpy().tobytes()
    frame['selected'] = frame.selected.astype(object)
    require(all(type(x) is bool for x in frame.selected) and
            frame.selected.tolist()==col.to_pylist() and
            frame.selected.to_numpy(dtype=bool).tobytes()==before,'lossless bool boxes')
    require(list(map(str,frame.dtypes))==record['dtypes'],'other dtype')
    return frame


class Reader:
    """Used only by the original artifact reader while checking fixed saved outputs."""
    DataFrame,Timestamp = pd.DataFrame,pd.Timestamp

    def __init__(self, targets):
        self.targets,self.seen = targets,{}

    def read_parquet(self, path):
        if path not in self.targets:
            return pd.read_parquet(path)
        key, record = self.targets[path]
        result = boxed(path,record)
        self.seen[key] = dict(rows=len(result),true=int(result.selected.sum()),
                              sha256=record['sha256'],reads=self.seen.get(key,{}).get('reads',0)+1)
        return result


def bindings():
    path = STATE/'postcheck114_bindings.json'
    require(artifacts.file_sha(path)==BIND,'binding changed')
    bind = json.loads(path.read_bytes())
    proof_guard(STATE/'c114_pipeline_parent01/proof.json')
    roots = {r:ROOT/f'data/run/diap_c114_{r}_01' for r in ('author','independent')}
    for role,root in roots.items():
        for name,sha in bind['roots'][role].items():
            require(artifacts.file_sha(root/name)==sha,'root seal')
    author = roots['author']/'selected'
    targets = {}
    for key,item in bind['affected'].items():
        manifest = artifacts.within(author,item['manifest'])
        require(artifacts.file_sha(manifest)==item['manifest_sha256'],'manifest digest')
        saved = json.loads(manifest.read_bytes())
        rec = item['artifact']
        require(saved['name']==key and saved['views']['primary']['artifacts']['decisions']==rec,'identity')
        path = artifacts.within(author,rec['path'])
        require(path.parent==manifest.parent/'primary','owner')
        targets[path] = key,rec
    require(len(targets)==5,'target count')
    return roots,targets


def postcheck():
    roots,targets = bindings()
    reader = Reader(targets)
    # No verifier function, dtype comparison, input digest or money path is replaced.
    with patch.object(artifacts,'pd',reader):
        result = compare_saved(roots['author'],roots['independent'])
    require(artifacts.pd is pd and bindings()==(roots,targets),'postcheck bindings')
    require(len(reader.seen)==5 and all(x['reads']>=3 for x in reader.seen.values()),'full coverage')
    require(result['status']=='PASS' and result['position_arrays']==238 and result['money_views']==14,'compare')
    result.update(strict_original='FAIL',postcheck='PASS',boxes=reader.seen,
                  bindings_sha256=BIND,adapter_sha256=artifacts.file_sha(Path(__file__)))
    return result


if __name__=='__main__':
    print(json.dumps(postcheck(),sort_keys=True,allow_nan=False))

"""Pure artifact adapter for C108 own archive; no fit/teacher/book imports."""
import json
import hashlib
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def iter_saved_views(out):
    """Yield one verified view at a time; bound memory in full-role comparison."""
    import pandas as pd
    out=Path(out);result=json.loads((out/'result.json').read_text())
    for record in result['records']:
        path=out/record['manifest']
        if path.is_symlink() or sha(path)!=record['manifest_sha256']:
            raise ValueError('callback manifest checksum changed')
        manifest=json.loads(path.read_text())
        for name,reference in manifest['views'].items():
            folder=path.parent/name;viewpath=folder/'manifest.json'
            if folder.is_symlink() or sha(viewpath)!=reference['sha256']:
                raise ValueError('view manifest checksum changed')
            meta=json.loads(viewpath.read_text());tables={}
            for key,artifact in meta['tables'].items():
                file=folder/artifact['path']
                if file.parent!=folder or file.is_symlink() or sha(file)!=artifact['sha256']:
                    raise ValueError('saved table checksum changed')
                tables[key]=pd.read_parquet(file)
            yield (record['name'],name),dict(tables=tables,metrics=meta['metrics'],metadata=meta['metadata'])


def load_saved_views(out):
    """Pure compatibility adapter for callers that explicitly need all tables."""
    return dict(iter_saved_views(out))

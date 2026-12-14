"""Write new, isolated R artifacts. Deduplicate only complete, identical serialized bytes."""
import ctypes
import errno
import hashlib
import os
from pathlib import Path
import sys
import pandas as pd
from c104_artifacts import directory_sync, file_sha, safe_component


def clone(source, destination):
    if sys.platform != 'darwin':
        return False
    fn = getattr(ctypes.CDLL(None,use_errno=True),'clonefile',None)
    if fn is None:
        return False
    fn.argtypes = [ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint32]
    fn.restype = ctypes.c_int
    if fn(os.fsencode(source),os.fsencode(destination),0)==0:
        return True
    code = ctypes.get_errno()
    if code in (errno.ENOTSUP,errno.ENOSYS,errno.EXDEV):
        return False
    raise OSError(code,os.strerror(code),str(destination))


class TableWriter:
    def __init__(self,root):
        self.location = Path(root).absolute()
        self.root = self.location.resolve(strict=True)
        self.files = {}

    def destination(self,path):
        path = Path(path).absolute()
        suffix = path.relative_to(self.location)
        path = self.root/suffix
        if '..' in suffix.parts or path.parent.resolve(strict=True)!=path.parent:
            raise ValueError('Expected a new table in this run')
        if os.path.lexists(path):
            raise FileExistsError(path)
        return path

    def write(self,frame,path):
        path = self.destination(path)
        if not isinstance(frame,pd.DataFrame):
            frame = pd.DataFrame(frame)
        payload = frame.to_parquet(index=False,engine='pyarrow',compression='zstd',compression_level=5)
        digest = hashlib.sha256(payload).hexdigest()
        prior = self.files.get(digest)
        if prior is not None:
            if prior.resolve(strict=True)!=prior or prior.stat().st_nlink!=1 or file_sha(prior)!=digest:
                raise ValueError('Previously saved table changed')
        if prior is not None and clone(prior,path):
            if path.samefile(prior) or path.is_symlink() or path.stat().st_nlink!=1:
                raise ValueError('Clone is not an independent file')
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        else:
            with path.open('xb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        directory_sync(path.parent)
        if file_sha(path)!=digest:
            raise ValueError('Saved bytes differ')
        self.files.setdefault(digest,path)
        return dict(path=str(path.relative_to(self.root)),sha256=digest,rows=len(frame),
                    columns=list(frame.columns),dtypes=[str(x) for x in frame.dtypes])


class CompactViews:
    """Mixin for a future RunStore. Never share a writer between runs."""
    def save_views(self,folder,result):
        if not hasattr(self,'_table_writer'):
            self._table_writer = TableWriter(self.root)
        views = {}
        for name,view in sorted(result['views'].items()):
            location = folder/safe_component(name)
            self._table_writer.destination(location)
            location.mkdir(exist_ok=False)
            directory_sync(folder)
            records = {}
            for key,frame in sorted(view['tables'].items()):
                records[key] = self._table_writer.write(frame,location/(safe_component(key)+'.parquet'))
            required = {'positions','events','trades','ledger','dni'}
            if not required.issubset(records):
                raise ValueError(f'Missing complete view tables: {required-set(records)}')
            views[name] = dict(artifacts=records,metadata=view.get('metadata',{}))
        return views

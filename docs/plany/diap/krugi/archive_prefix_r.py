"""Lossless copy-on-write of new position tables in the current run only."""
import hashlib
import os
from pathlib import Path
import stat
from archive_r import CompactViews,TableWriter,clone
from c104_artifacts import directory_sync,file_sha

BLOCK = 65536


def confirm(path,digest):
    if (path.resolve(strict=True)!=path or path.stat().st_nlink!=1 or
            not path.is_file() or file_sha(path)!=digest):
        raise ValueError('Previous table changed')


def difference(path,source,payload):
    # Only a freshly cloned destination may be modified. The source stays read-only.
    original = source.stat()
    dest = path.lstat()
    if not stat.S_ISREG(dest.st_mode) or dest.st_nlink!=1 or os.path.samestat(original,dest):
        raise ValueError('Expected an independent regular clone')
    fd = os.open(path,os.O_RDWR|os.O_NOFOLLOW)
    with os.fdopen(fd,'r+b',buffering=0) as f:
        if not os.path.samestat(dest,os.fstat(fd)):
            raise ValueError('Destination changed')
        written = 0
        for offset in range(0,len(payload),BLOCK):
            data = payload[offset:offset+BLOCK]
            f.seek(offset)
            if f.read(len(data))!=data:
                f.seek(offset)
                n = f.write(data)
                if n!=len(data):
                    raise OSError('Incomplete block')
                written += n
        if dest.st_size!=len(payload):
            f.truncate(len(payload))
        os.fsync(fd)
    return written


class PositionsWriter(TableWriter):
    def __init__(self,root):
        super().__init__(root)
        self.starts = {}
        self.written = self.total = self.copies = 0

    def write(self,frame,path):
        if Path(path).name!='positions.parquet' or len(frame)==0:
            return super().write(frame,path)
        path = self.destination(path)
        # One row group keeps the position vector separate from all preceding columns.
        payload = frame.to_parquet(index=False,engine='pyarrow',row_group_size=len(frame),
                                   compression='zstd',compression_level=5)
        digest = hashlib.sha256(payload).hexdigest()
        key = hashlib.sha256(payload[:BLOCK]).digest()
        entry = self.starts.get(key)
        if entry:
            prior,expected = entry
            confirm(prior,expected)
        if entry and clone(prior,path):
            self.written += difference(path,prior,payload)
            confirm(prior,expected)
            self.copies += 1
        else:
            with path.open('xb') as f:
                self.written += f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        directory_sync(path.parent)
        confirm(path,digest)
        self.total += len(payload)
        self.starts.setdefault(key,(path,digest))
        return dict(path=str(path.relative_to(self.root)),sha256=digest,rows=len(frame),
                    columns=list(frame.columns),dtypes=[str(x) for x in frame.dtypes])


class PrefixViews(CompactViews):
    def save_views(self,folder,result):
        if not hasattr(self,'_table_writer'):
            self._table_writer = PositionsWriter(self.root)
        return super().save_views(folder,result)

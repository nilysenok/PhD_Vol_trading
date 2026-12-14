"""Ordinary Parquet with a fail-closed budget for each isolated output tree."""
import os
from pathlib import Path
import pandas as pd

from archive_r import TableWriter, clone as native_clone
from archive_prefix_r import BLOCK, difference
from c104_artifacts import directory_sync
from c131_budget import Budget, META, checked_bytes, digest, ensure, regular


def patch_bytes(old,new):
    """Charge whole touched blocks including a possible truncation boundary."""
    touched = {i for i in range(0,len(new),BLOCK) if old[i:i+BLOCK]!=new[i:i+BLOCK]}
    if len(new)<len(old):
        touched.add(len(new)//BLOCK*BLOCK)
    return len(touched)*BLOCK


class Writer(TableWriter):
    def __init__(self,root,budget,*,clone=None):
        ensure(Path(root)==budget.root/'selected' and Path(root).resolve(strict=True)==Path(root)
               and Path(root).is_dir() and not any(Path(root).iterdir()),'New selected tree required')
        super().__init__(root)
        self.identity = self.root.lstat()
        self.budget = budget
        self.clone = native_clone if clone is None else clone
        self.starts = {}
        self.copies = 0
        self.written = 0
        self.known = {}

    def _prior(self,path):
        ensure(self.root in path.parents and path in self.known,'Not an artifact of this writer')
        original,expected = self.known[path]
        ensure(os.path.samestat(original,regular(path)),'Changed prior')
        raw = checked_bytes(path)
        ensure(digest(raw)==expected,'Damaged prior')
        return raw

    def write(self,frame,path):
        ensure(Path(path).is_absolute() and os.path.samestat(self.root.lstat(),self.identity),
               'Invalid table root')
        path = self.destination(self.budget.destination(path))
        ensure(isinstance(frame,pd.DataFrame) and frame.columns.is_unique,'Invalid table')
        ensure(frame.index.name is None and frame.index.dtype.kind in 'iu' and frame.index.equals(pd.RangeIndex(len(frame))),
               'Noncanonical row index would be lost')
        special = path.name=='positions.parquet'
        if special:
            ensure(len(frame.columns)>0 and frame.columns[-1]=='position','Expected position last')
        options = dict(row_group_size=len(frame)) if special and len(frame)>0 else {}
        data = frame.to_parquet(index=False,engine='pyarrow',compression='zstd',compression_level=5,**options)
        full = digest(data)
        index = self.starts if options else self.files
        key = (digest(data[:BLOCK]),tuple(frame.columns),tuple(map(str,frame.dtypes))) if options else full
        prior = index.get(key)
        charge = self.budget.roundup(len(data))
        old = None if prior is None else self._prior(prior)
        cost = charge if old is None else min(charge,patch_bytes(old,data))
        with self.budget.operation(META+cost, META+charge, len(data)):
            if prior is not None and self.clone(prior,path):
                ensure(not os.path.samestat(regular(path),regular(prior)) and
                       checked_bytes(path)==old,'Bad clone')
                actual = difference(path,prior,data)
                ensure(actual<=cost,'Unexpected patch extent')
                self.written += actual
                self.copies += 1
            else:
                if cost<charge:
                    self.budget.check(charge-cost,charge+META)
                    self.budget.estimate += charge-cost
                self.budget.create(path,data)
                self.written += len(data)
            directory_sync(path.parent)
            ensure(digest(checked_bytes(path))==full,'Wrong target')
            if prior is not None:
                self._prior(prior)
        self.known[path] = regular(path),full
        index.setdefault(key,path)
        return dict(path=str(path.relative_to(self.root)),sha256=full,rows=len(frame),
                    columns=list(frame.columns),dtypes=[str(x) for x in frame.dtypes])

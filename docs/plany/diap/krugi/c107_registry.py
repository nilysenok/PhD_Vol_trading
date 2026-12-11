"""C107 one-row append-only attempt accounting, only after durable START."""
import csv
import fcntl
import os
from pathlib import Path
from c104_registry import HEADER
from c104_artifacts import directory_sync


def append_start(path, name, parameter, start):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = list(csv.reader(stream))
        if rows and rows[0] != HEADER:
            raise ValueError('Unexpected C107 accounting CSV schema')
        previous = rows[1:] if rows else []
        text = f'C107 {name}; START; size=1; parameter={parameter}'
        if any(row[1].startswith(f'C107 {name};') for row in previous):
            text += '; повтор просмотра'
        for key in ('attempt_id', 'run_id', 'provenance_sha256'):
            text += '; '+key+'='+start[key]
        if name.startswith('control_'):
            text += '; 4fixedviews; PRIMARY=normalized_cut_fullraw'
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if not rows:
            writer.writerow(HEADER)
        writer.writerow([len(previous)+1, text, *['']*6])
        stream.flush()
        os.fsync(stream.fileno())
        directory_sync(path.parent)
        fcntl.flock(stream, fcntl.LOCK_UN)

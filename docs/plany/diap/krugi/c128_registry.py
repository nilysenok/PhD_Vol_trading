"""Own C128 append-only attempt accounting after durable START."""
import csv
import fcntl
import os
from pathlib import Path
from c104_registry import HEADER
from c104_artifacts import directory_sync


def append_start(path, name, start):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = list(csv.reader(stream))
        if rows and rows[0] != HEADER:
            raise ValueError('C128 attempt schema changed')
        count = len(rows)-1 if rows else 0
        text = f'{name}; START; loss memory and group recovery and controls; offset0'
        for key in ('attempt_id', 'run_id', 'provenance_sha256'):
            text += '; '+key+'='+start[key]
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if not rows:
            writer.writerow(HEADER)
        writer.writerow([count+1, text, *['']*6])
        stream.flush()
        os.fsync(stream.fileno())
        directory_sync(path.parent)
        fcntl.flock(stream, fcntl.LOCK_UN)

"""Append-only conservative START accounting; only actual authorized callbacks."""
import csv
import fcntl
import os
from pathlib import Path
from c104_artifacts import directory_sync

HEADER = ['n', 'opisanie_ili_pravilo', 'R_sharpe_ew', 'R1_sharpe_ew', 'R2_sharpe_ew',
          'R_dohodnost_pct', 'R_prosadka_pct', 'R_dolya_pribylnyh_dnej_pct']


def append_start(path, name, start):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = list(csv.reader(stream))
        if rows and rows[0] != HEADER:
            raise ValueError('Unexpected C110 accounting schema')
        previous = rows[1:] if rows else []
        attempt = start['attempt_id']
        if any('attempt_id='+attempt in row[1] for row in previous):
            raise ValueError('Duplicate actual attempt START accounting')
        text = f'C110 prereg778407cf6 {name}; START; size1; B0 UNKNOWN standalone'
        for key in ('attempt_id', 'run_id', 'provenance_sha256'):
            text += '; '+key+'='+start[key]
        if name.startswith('control_'):
            text += ';4fixedviews; PRIMARY=normalized_cut_fullraw'
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if not rows:
            writer.writerow(HEADER)
        writer.writerow([len(previous)+1, text, *['']*6])
        stream.flush()
        os.fsync(stream.fileno())
        directory_sync(path.parent)
        fcntl.flock(stream, fcntl.LOCK_UN)

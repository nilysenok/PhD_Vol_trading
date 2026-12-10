"""Append-only view accounting. Called only after durable attempt START."""
import csv
import fcntl
import os
from pathlib import Path

HEADER = ['n', 'opisanie_ili_pravilo', 'R_sharpe_ew', 'R1_sharpe_ew', 'R2_sharpe_ew',
          'R_dohodnost_pct', 'R_prosadka_pct', 'R_dolya_pribylnyh_dnej_pct']


def append_start(path, name, parameter, start):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        reader = csv.reader(stream)
        rows = list(reader)
        if rows and rows[0] != HEADER:
            raise ValueError('Unexpected C104 accounting schema')
        previous = rows[1:] if rows else []
        text = f'C104 {name}; START; size=1; parameter={parameter}'
        if any(row[1].startswith(f'C104 {name};') for row in previous):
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
        fcntl.flock(stream, fcntl.LOCK_UN)

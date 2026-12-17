"""Synthetic scope test only; never opens repository forecast files."""
from datetime import datetime
from pathlib import Path
import tempfile
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from . import h152_metadata2018 as m


def check():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.object(m, 'digest', side_effect=AssertionError('unauthorized read')):
            try:
                m.collect({}, {}, root/'denied')
            except PermissionError:
                pass
            else:
                raise AssertionError('default grant opened')
        rows = [dict(ticker=n, date=datetime(2018, 1, 3), tp=datetime(2018, 1, 4),
                     H152_P22=123., rv=456., w=789., loss=987.) for n in m.NAMES]
        rows += [dict(rows[0], date=datetime(2019, 1, 3), tp=datetime(2019, 1, 4)),
                 dict(rows[0], date=datetime(2018, 12, 31), tp=datetime(2019, 1, 3)),
                 dict(rows[0], date=datetime(2017, 12, 29), tp=datetime(2018, 1, 3))]
        paths = {h: root/f'synthetic_h{h}.parquet' for h in (1, 5, 22)}
        for p in paths.values():
            pq.write_table(pa.Table.from_pylist(rows), p)
        expected = {h: m.digest(p) for h, p in paths.items()}
        seen = []
        original = m.project
        def tracked(path):
            seen.append(path)
            return original(path)
        with patch.object(m, 'project', side_effect=tracked):
            result = m.collect(paths, expected, root/'out', authorized=True)
        assert len(seen) == 3 and result['passed']
        for row in result['artifacts'].values():
            assert row['rows'] == 17 and set(row['counts'].values()) == {1}
            assert row['projected_columns'] == list(m.COLUMNS)
            text = (root/'out'/row['keyfile']).read_text()
            assert '2019' not in text and '123' not in text and '456' not in text
        with patch.object(m, 'project', side_effect=AssertionError('before all SHA')):
            try:
                m.collect(paths, expected | {22: '0'*64}, root/'bad', authorized=True)
            except ValueError as error:
                assert 'SHA_MISMATCH' in str(error)
            else:
                raise AssertionError('bad identity accepted')
        assert (root/'bad'/'RUN_INTENT.json').exists()
        try:
            m.collect(paths, expected, root/'out', authorized=True)
        except FileExistsError:
            pass
        else:
            raise AssertionError('repeat overwritten')
    print('PASS synthetic only: closed/default, exact3 opaque first, metadata projection, 2019 purge, no-overwrite')


if __name__ == '__main__':
    check()

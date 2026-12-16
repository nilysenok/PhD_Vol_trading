"""Synthetic metadata caller839 checks only; no real archive/source reads."""
import ast
from pathlib import Path
import numpy as np
from models_v2.gl3v.gibrid.screen838 import metadata as r1_metadata
from models_v2.gl3v.gibrid.screen839 import ALLOWED, metadata, potential_gates


def main():
    rng = np.random.default_rng(8395)
    for m in (8, 9, 17):
        n = m*26
        index = np.repeat(np.arange(m), 26)
        origin = np.concatenate([np.arange(26)+i for i in range(m)])
        z, c, q = (rng.uniform(-1, 1, (n, k)) for k in (3, 3, 2))
        c = (c+1)/2
        query_z = rng.uniform(-1, 1, (30, 17, 3)); query_z[:, m:] = np.nan
        query_z[0, 0] = np.nan
        valid = np.ones((30, 17), bool)
        old = r1_metadata(index, origin, z, c, q, origin//5, np.ones(n, bool),
            query_z, np.zeros((30, 3)), np.zeros((30, 2)), np.ones(30, bool),
            np.zeros((30, 17), int), np.ones((30, 17)), valid)
        arrays = dict(train_i=index, train_s=origin, train_z=z, train_c=c, train_q=q, **old)
        rank = metadata(arrays)
        assert int(old['D']) == 25+m and int(old['D']) > 26
        if m < 9:
            assert not rank['potential'] and rank['global_cold']
            assert np.isnan(rank['mu']).all() and not rank['helmert'].any()
            continue
        assert rank['potential'] and int(rank['rank']) == 2*(m-1)
        assert int(rank['design_columns_I']) == 7*m+2 and int(rank['design_columns_S']) == 9*m
        np.testing.assert_allclose(rank['helmert'].sum(0), 0, atol=1.e-14)
        for i in range(m):
            np.testing.assert_array_equal(rank['mu'][i], q[index == i].mean(0))
            np.testing.assert_array_equal(rank['nu'][i], c[index == i].mean(0))
        bad = metadata(dict(arrays, train_q=2*c[:, :2]-1))
        assert not bad['potential'] and int(bad['rank']) == 0
        assert bad['reference'] > 0 and bad['tolerance'] == 1.e-12*bad['reference']
    blocks = []
    for tag, year in (('full', 2016), ('T2019', 2018)):
        periods = [f'{y}Q{j}' for y in range(2015, year) for j in (1, 2, 3, 4)]+[str(year)]
        for h in (1, 5, 22):
            blocks.extend(dict(branch=tag, h=h, block=block, potential=int(block != '2015Q1')) for block in periods)
    gates = potential_gates(blocks)
    assert len(gates) == 6 and all(row['potential'] for row in gates)
    blocks[1]['potential'] = 0
    assert not all(row['potential'] for row in potential_gates(blocks))
    assert not any(key in ALLOWED for key in ('train_r', 'historical_r', 'Y', 'beta_private', 'beta_shared', 'forecasts'))
    # Reader-field restriction and gate ordering checked without calling real preflight.
    source = Path('models_v2/gl3v/gibrid/screen839.py').read_text()
    tree = ast.parse(source)
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    calls = [node for node in ast.walk(run) if isinstance(node, ast.Call)]
    gate = min(node.lineno for node in calls if isinstance(node.func, ast.Name) and node.func.id == 'preflight')
    loads = [node.lineno for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == 'load']
    assert loads and gate < min(loads)
    assert not any((isinstance(node.func, ast.Name) and node.func.id in ('solve', 'predict')) or
                   (isinstance(node.func, ast.Attribute) and node.func.attr in ('solve', 'predict')) for node in calls)
    print('PASS: metadata-only839 m8cold/m9/m17/center/anchoredrank/global3of4-9of12/gate-before-reader/response-free')


if __name__ == '__main__':
    main()

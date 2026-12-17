"""Execute producer hash statements on invented specs: no query support in cut ID."""
import argparse
import ast
from hashlib import sha256
from pathlib import Path
import numpy as np
from models_v2.gl3v.gibrid.options_cohort841 import flatten
from models_v2.gl3v.gibrid.own_lj_io import packet


def check():
    path = Path(__file__).parents[4]/'models_v2/gl3v/gibrid/options_replay841.py'
    tree = ast.parse(path.read_text())
    assign = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)]
    first = next(n for n in assign if any(isinstance(t, ast.Name) and t.id == 'past_parameters' for t in n.targets))
    second = next(n for n in assign if any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
        and t.value.id == 'out' and isinstance(t.slice, ast.Constant) and t.slice.value == 'parameter_sha' for t in n.targets))
    code = compile(ast.fix_missing_locations(ast.Module(body=[first, second], type_ignores=[])), str(path), 'exec')
    def run(potential, center):
        space = dict(spec={'potential': np.array(potential), 'active': np.array([0, 1]),
            'geometry': {'means': np.array([center, 2.]), 'D': np.array(30)}}, out={},
            flatten=flatten, sha256=sha256, packet=packet, np=np)
        exec(code, space)
        assert 'potential' not in space['past_parameters']
        return str(space['out']['parameter_sha'])
    assert run(False, 1.) == run(True, 1.)
    assert run(False, 1.) != run(False, 1.01)
    print('PASS 841 actual producer hash statements: query-support invariant/past-geometry sensitive; readers 0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args(); check()

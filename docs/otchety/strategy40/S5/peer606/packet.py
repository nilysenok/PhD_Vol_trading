"""Pure decoding of a supplied 39-table packet. No access to files or journals."""
import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import re
from typing import Optional, Tuple

from .invariants import Difference, require, same_keys


@dataclass(frozen=True)
class Seal:
    digest: str
    rows: int
    columns: Tuple[str, ...]
    size: Optional[int] = None

    def __post_init__(self):
        require(re.fullmatch('[a-f0-9]{64}', self.digest), 'invalid signature')
        require(type(self.rows) is int and self.rows >= 0, 'invalid row count')
        require(self.size is None or type(self.size) is int and self.size >= 0, 'invalid size')
        require(self.columns and len(set(self.columns)) == len(self.columns)
                and all(x and x.strip() == x for x in self.columns), 'invalid columns')


def decode(data, seals):
    require(len(seals) == 39, 'table count', len(seals))
    same_keys(data, seals, 'sealed packet')
    for key, seal in seals.items():
        raw = data[key]
        require(type(raw) is bytes, key, 'binary copy')
        require(seal.size is None or len(raw) == seal.size, key, 'size')
        require(sha256(raw).hexdigest() == seal.digest, key, 'digest')
    # No header, cell, or text decoding until ALL signatures have been compared.
    out = {}
    for key, seal in seals.items():
        raw = data[key]
        require(b'\x00' not in raw, key, 'NUL')
        it = csv.reader(StringIO(raw.decode('utf-8'), newline=''), strict=True)
        names = tuple(next(it, ()))
        require(names == seal.columns, key, 'columns', names)
        table = []
        for i, cells in enumerate(it):
            require(len(cells) == len(names), key, 'width', i)
            table.append(dict(zip(names, cells)))
        require(len(table) == seal.rows, key, 'rows', len(table), seal.rows)
        out[key] = table
    return out


def ratio(num, den):
    """Take integer strings directly, including values too large for binary64."""
    require(isinstance(num, str) and isinstance(den, str), 'fraction must use strings')
    if not num and not den:
        return None
    require(re.fullmatch(r'-?(0|[1-9][0-9]*)', num) and re.fullmatch(r'[1-9][0-9]*', den),
            'fraction format', num, den)
    return Fraction(int(num), int(den))


def sensitivity(mass, fields, stable, check, where):
    """Each argument in fields is (num, den, sign, reported, left, right), in bp."""
    require(len(fields) == 3, where, 'three methods')
    d = Difference(mass, tuple(ratio(n, z) for n, z, *_ in fields), stable)
    d.verify([v[3] for v in fields], [v[2] for v in fields], stable, check, where)
    for i, (_, _, _, _, left, right) in enumerate(fields):
        if not mass:
            require(left is None and right is None, where, 'nonempty means at zero')
        else:
            require(left is not None and right is not None, where, 'missing side')
            check.close(left-right, d.values[i], (where, i, 'mean difference'))
    return d


def common_effects(before, kept, weighted, check, where):
    """Means for a nonempty comparison. Return removal and reweighting effects separately."""
    a, b, c = (left-right for left, right in (before, kept, weighted))
    removed = (kept[0]-before[0]) - (kept[1]-before[1])
    reweighted = (weighted[0]-kept[0]) - (weighted[1]-kept[1])
    check.close(removed, b-a, (where, 'retention'))
    check.close(reweighted, c-b, (where, 'weights'))
    return removed, reweighted

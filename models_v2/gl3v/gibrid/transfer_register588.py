"""Append-only inventory of transfer estimates, separate from evaluation openings."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from math import isfinite

from .early_register552 import ROOT


def inventory(n):
    if n<588:
        raise ValueError(n)
    path = ROOT/f'early_{n}/transfer.csv'
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    rows = csv.DictReader(StringIO(raw.decode()))
    out = StringIO()
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow('round branch block h k field value attempts openings source sha256'.split())
    expected = set()
    for branch,year in [('full',2016),('T2019',2018)]:
        names = [f'{y}Q{j}' for y in range(2015,year) for j in range(1,5)] + [str(year)]
        expected.update(product([branch],names,[1,5,22],[5,22,63]))
    for row in rows:
        key = row['branch'],row['block'],int(row['h']),int(row['k'])
        expected.remove(key)
        for anchor,kind in product(('5','22'),('a','new','t','p')):
            field = kind+anchor
            if not isfinite(float(row[field])) or float(row[field])<0.:
                raise ValueError((key,field))
            writer.writerow([n,*key,field,row[field],1,0,path.relative_to(ROOT),digest])
    if expected:
        raise ValueError(expected)
    return out.getvalue()


def cross(n):
    path = ROOT/f'early_{n}'/('CONTROLS.csv' if n==590 else 'CROSS.csv')
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    out = StringIO()
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow('round branch block h k method anchor value attempts openings source sha256'.split())
    key = lambda row: tuple(row[x] for x in ('branch','block','h','k'))
    with (path.parent/'transfer.csv').open() as f:
        diag = {key(r):r for r in csv.DictReader(f)}
    expected = set(product(diag, ('I','G','D','X','R','W','WE') if n==590 else 'IGD', ('5','22')))
    for row in csv.DictReader(StringIO(raw.decode())):
        i,method,anchor = key(row),row['method'],row['anchor']
        expected.remove((i,method,anchor))
        value = row['loss']
        if not isfinite(float(value)) or float(value)<0:
            raise ValueError(row)
        if method=={'5':'I','22':'G','63':'D'}[i[-1]]:
            if float(value)!=float(diag[i]['new'+anchor]):
                raise ValueError(row)
            continue
        writer.writerow([n,*i,method,anchor,value,1,0,path.relative_to(ROOT),digest])
    if expected or len(diag)!=162:
        raise ValueError(expected)
    return out.getvalue()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    target = ROOT/f'g006/knowledge/TRANSFER_{args.n}.csv'
    data = inventory(args.n)
    if args.check:
        if data.encode()!=target.read_bytes():
            raise ValueError(target)
    else:
        with target.open('x') as out:
            out.write(data)
    print(len(data.splitlines())-1,'early transfer controls')

    if args.n in (589,590):
        target = ROOT/f'g006/knowledge/CROSS_{args.n}.csv'
        data = cross(args.n)
        if args.check:
            if data.encode()!=target.read_bytes():
                raise ValueError(target)
        else:
            with target.open('x') as out:
                out.write(data)
        print(len(data.splitlines())-1,'early off-diagonal controls')

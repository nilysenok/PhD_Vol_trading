"""Document and previously registered independent aggregate checks only."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

R = Path(__file__).resolve().parents[1]
used = set()


def text(rel):
    p = R / rel
    used.add(p)
    return p.read_text()


def rows(rel):
    return list(csv.DictReader(text(rel).splitlines()))


review = text('review_790/REVIZIYA.md')
links = re.findall(r'\]\(([^)]+)\)', review)
local = [x for x in links if not x.startswith('https://')]
assert all((R / 'review_790' / x).is_file() for x in local)
joint = text('review_790/JOINT_781_790.txt')
assert '39 passed in 2.43s' in joint
detail = rows('proverka/detail789.csv')
v = [x for x in detail if x['branch'] == 'T2019'
     and x['block'] == '2018' and x['rule'] == 'V']
assert len(v) == 17
total = sum(D(x['gain']) for x in v)
pair = sum(D(x['gain']) for x in v if x['ticker'] in ('MTLR', 'OGKB'))
share = 100 * pair / total
assert f'{share:.2f}' == '95.44'
for x in detail:
    if (x['branch'], x['block'], x['rule']) == ('T2019', '2018', 'D') and x['ticker'] in ('MTLR', 'OGKB'):
        assert D(x['low']) < 0 < D(x['high']) and D(x['weight']) == 0
v2016 = [x for x in detail if (x['branch'], x['block'], x['rule']) == ('full', '2016', 'V')]
assert sum(D(x['gain']) for x in v2016) < 0 < total
g789 = rows('proverka/gate789.csv')
assert len(g789) == 16
assert sum(int(x['eligible']) for x in g789) == 16
assert sum(int(x['passed']) for x in g789) == 0
summary = rows('proverka/summary790.csv')
assert len(summary) == 270
flips = 0
for branch, year in [('full', '2016'), ('T2019', '2018')]:
    for h in ('1', '5', '22'):
        z = {x['channel']: x for x in summary if
             (x['branch'], x['block'], x['h']) == (branch, year, h)}
        flips += (int(z['A']['D']) > 0) != (int(z['E']['D']) > 0)
        if (year, h) == ('2018', '22'):
            assert int(z['E']['D']) < 0 < int(z['E']['max_day'])
            assert int(z['E']['max_name']) < 0
            assert z['E']['first_max'] == '2018-05-11'
            assert (z['E']['pairs'], z['I']['pairs']) == ('455532', '83163')
assert flips == 2
gate790 = rows('proverka/gate790.csv')
for branch, wins in [('full', '3'), ('T2019', '10')]:
    row = next(x for x in gate790 if
               (x['branch'], x['h'], x['channel']) == (branch, '1', 'E'))
    assert row['raw_pass'] == '1' and row['raw_wins'] == wins
for n in range(781, 791):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
for rel in ['OTCHET_krugi_783_785.md', 'OTCHET_krugi_786_788.md',
            'g006/knowledge/BAND791_CHECK.md', 'g006/knowledge/LITERATURE790_CHECK.md',
            'g006/sources/S81_CHECK.md', 'g006/sources/S82_CHECK.md',
            'g006/sources/S83_CHECK.md', 'g006/sources/S84_CHECK.md']:
    text(rel)
assert '200138' in review and '200138' in text('OTCHET_krugi_786_788.md')
result = dict(status='PASS', source_share_percent=str(share), sign_flips=flips,
              joint_tests=39, joint_seconds='2.43', local_links=len(local),
              external_links=len(links) - len(local), cumulative=200138,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('REVIZIYA790_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: documents, links, 39-test log, 95.44%, two sign flips, count 200138')

"""Reconcile the chart with the joint intervals and the signed instrument scores."""
from pathlib import Path
import csv
import json
import re
import sys

root = Path(__file__).resolve().parent
chart = root/'volatility-path.html'
html = chart.read_text()
keys = re.findall(r'<option value="([^"]+)">', html)
assert len(keys) == 9
with (root/'bands.csv').open() as f:
    bands = list(csv.DictReader(f))
with (root/'result/tasks.csv').open() as f:
    instruments = list(csv.DictReader(f))

data = {}
for year in ('2016', '2018'):
    data[year] = {}
    for key in keys:
        if key.startswith('h'):
            names = [r for r in instruments if r['round']=='2142' and r['block']==year and r['h']==key[1:]]
            assert len({r['ticker'] for r in names})==len(names)==17
            points = [[r['ticker'], float(r['gap'])] for r in names]
            assert all(int(r['better']) == int(float(r['gap']) < 0) for r in names)
        else:
            rows = {int(r['h']):r for r in bands if r['year']==year and r['contrast']==key}
            points = [[float(rows[h][n]) for n in ('delta','lower','upper')] for h in range(23)]
            assert abs(sum(v[0] for v in points[1:])/22-points[0][0])<1e-12
        data[year][key] = points

a = html.index('id="g006-source">') + len('id="g006-source">')
b = html.index('</script>', a)
if sys.argv[1:] == ['--populate']:
    assert json.loads(html[a:b]) == {}
    data_str = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('], [', '],\n    [')
    chart.write_text(html[:a]+'\n  '+data_str+'\n  '+html[b:])
    html = chart.read_text()
    b = html.index('</script>', a)
else:
    assert not sys.argv[1:]
assert json.loads(html[a:b]) == data
assert len(html.encode()) < 1000000
assert all(html.count('id="g006-'+key+'"')==1 for key in re.findall(r'el\("([a-z]+)"\)',html))
print('PASS 2 years, 276 paired contrasts, 102 signed personal gaps')

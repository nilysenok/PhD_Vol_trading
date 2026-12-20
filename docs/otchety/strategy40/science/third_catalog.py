"""Восьмая серия С3 идёт. Добавляем подборку для девятой без перенумерации."""
import argparse
from collections import Counter
import json

if __package__:
    from . import next_catalog as previous
else:
    import next_catalog as previous

base = previous.base
SOURCE = base.HERE / 'third_metadata.jsonl'
BATCH = [('macro', 'Смысл макроэкономических новостей и аукционы'),
         ('orders', 'Длительные поручения и окончание движения')]
SSRN = '10.2139/ssrn.3495741'


def verify_reference(key, row, md):
    doi = base.doi(row)
    base.check(doi in md, key+' DOI')
    ref = md[doi]
    provider = 'DataCite' if key in ('S3-09-02', 'S3-09-03') else 'Crossref'
    base.check(ref.get('provider', 'Crossref') == provider, key+' provider')
    authors = list(ref['author'])
    if key == 'S3-09-01':
        base.check(authors == ['Bank of Russia', 'Tishin'], 'affiliation')
        authors = authors[1:]
    base.check(authors and all(a and base.flat(a) in base.flat(row['authors'])
                               for a in authors), key+' authors')
    if key == 'S3-09-11':
        base.check(doi == SSRN and ref['title'] == 'Post Macroeconomic Announcement Reversal'
                   and ref['dates']['issued'] == 2019 and row['year'] == '2021'
                   and row['title'] == 'Stock returns on post macroeconomic announcement days'
                   and 'abstract_id=3495741' in row['locator']
                   and 'CIRF-294.pdf' in row['locator'], 'SSRN version')
    else:
        base.check(int(row['year']) in ref['dates'].values(), key+' year')
        base.check(base.flat(ref['title']) == base.flat(row['title']), key+' title')


def build():
    raw, chosen, tags = previous.build()
    base.check(base.index(raw, chosen, tags) == (base.HERE/'next_registry.csv').read_text(), 'prior index')
    items = list(map(json.loads, SOURCE.read_text().splitlines()))
    md = {r['doi']: r for r in items}
    base.check(len(md) == len(items) == 40, 'metadata')
    titles = {base.flat(r['title']) for r, _, _ in raw.values()}
    versions = {s for r, _, _ in raw.values() for s in (base.doi(r), base.manuscript(r), r['url']) if s}
    for group, (name, topic) in enumerate(BATCH):
        file = 'S3/09/'+name+'.jsonl'
        lines = (base.HERE / file).read_text().splitlines()
        base.check(len(lines) == 20, file)
        for n, line in enumerate(lines, 1):
            ident = f'S3-09-{group*20+n:02}'
            row = json.loads(line)
            base.check(ident not in raw and base.flat(row['title']) not in titles, ident+' prior title')
            base.check(not versions.intersection((base.doi(row), base.manuscript(row), row['url'])),
                       ident+' prior version')
            verify_reference(ident, row, md)
            raw[ident] = (row, file, n)
            chosen[ident] = row
            tags[ident] = topic
    base.distill(chosen)
    base.check({base.doi(r) for i,r in chosen.items() if i.startswith('S3-09-')} == set(md), 'unlinked DOI')
    base.check(len(chosen) == 280 and len(raw) == 306, 'inventory')
    return raw, chosen, tags


def render(chosen, tags):
    html = base.page(chosen, tags)
    html = html.replace('160 работ для следующего пересмотра.',
                        '280 работ для четырёх стратегий. В третью подборку вошли 40 исследований для С3‑09.')
    html = html.replace('>160 работ<', '>280 работ<')
    selector = ('<label>Подборка<select id="wave"><option value="">Все подборки</option>'
                '<option value="1">Первая · 160</option><option value="2">Вторая · 80</option>'
                '<option value="3">С3‑09 · 40</option></select></label>')
    html = html.replace('<label>Тема', selector+'\n<label>Тема')
    html = html.replace('const keep=box.id.startsWith(s)', '''const wave=box.id.startsWith("S3-09-")?"3":box.id.split("-").length===3?"2":"1";
  const keep=(!el("wave").value||el("wave").value===wave)&&box.id.startsWith(s)''')
    base.check('const wave=' in html and 'id="wave"' in html and html.count('<details id=') == 280
               and '160 работ' not in html, 'render')
    return html


def main(write=False):
    raw, chosen, tags = build()
    for name,value in [('third_registry.csv',base.index(raw,chosen,tags)),
                       ('third_catalog.html',render(chosen,tags))]:
        dest = base.HERE / name
        if write:
            dest.write_text(value)
        base.check(value == dest.read_text(), name)
    for k in ('S3-09-', ''):
        records = [r for i, r in chosen.items() if i.startswith(k)]
        print(k or 'Всего', len(records), Counter(r['evidence'] for r in records),
              sum(bool(base.doi(r)) for r in records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    main(parser.parse_args().write)

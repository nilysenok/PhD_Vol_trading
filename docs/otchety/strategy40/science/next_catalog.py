"""Вторая подборка, не меняющая закреплённых адресов и номеров первой."""
import argparse
from collections import Counter
import json

if __package__:
    from . import catalog as base
else:
    import catalog as base

BATCH = {
    'S2/11/flows': (1, 'Принудительные потоки и налоги'),
    'S2/11/news': (21, 'Новости, внимание и реакция на раскрытие'),
    'S3/08/basis': (1, 'Связи между рынками и базис'),
    'S3/08/network': (21, 'Связи производств и кредиторов'),
}
SOURCE = base.HERE / 'next_metadata.jsonl'
RU = '10.18721/je.10318'


def additions():
    for path, (offset, topic) in BATCH.items():
        name = path + '.jsonl'
        lines = (base.HERE / name).read_text().splitlines()
        base.check(len(lines) == 20, path)
        for n, line in enumerate(lines, 1):
            ident = path[:5].replace('/', '-') + '-%02d' % (offset+n-1)
            yield ident, json.loads(line), name, n, topic


def bibliographic(key, row, md):
    d = base.doi(row)
    if key == 'S3-08-01':
        base.check(d is None and 'cfrn.com.cn/' in row['url'] and row['year'] == '2017'
                   and row['authors'] == 'Qingfeng Liu, Qingzhong Ma, Hui Sono'
                   and row['title'].endswith('Markets of China, India, and Russia'), key)
        return
    base.check(d in md, key+' DOI')
    ref = md[d]
    expected = 'DataCite' if d == RU or d.startswith('10.48550/') else 'Crossref'
    base.check(ref.get('provider', 'Crossref') == expected, key+' provider')
    base.check(base.flat(ref['title']) == base.flat(row['title']), key+' title')
    base.check(int(row['year']) in ref['dates'].values(), key+' year')
    authors = list(ref['author'])
    if key == 'S3-08-12':
        # The registry also lists the author's institution.
        base.check(authors == ['Russian Presidential Academy of National Economy and Public Administration',
                               'Shumilov'], key+' affiliation')
        authors = authors[1:]
    if key == 'S2-11-16':
        base.check(authors[0] == 'Ivkovich', key+' transliteration')
        authors[0] = 'Ivković'
    base.check(authors and all(a and base.flat(a) in base.flat(row['authors'])
                               for a in authors), key+' authors')


def build():
    raw, chosen, tags = base.select()
    base.check(base.index(raw, chosen, tags) == (base.HERE/'registry.csv').read_text(), 'prior index')
    prior = {base.flat(r['title']) for r, _, _ in raw.values()}
    old_urls = {u for r, _, _ in raw.values()
                for u in (base.doi(r), base.manuscript(r), r['url']) if u}
    entries = [json.loads(s) for s in SOURCE.read_text().splitlines()]
    md = {item['doi']: item for item in entries}
    base.check(len(entries) == len(md) == 79, 'DOI count')
    more = {}
    for key, row, filename, n, topic in additions():
        base.check(key not in raw and base.flat(row['title']) not in prior, key+' prior title')
        base.check(not old_urls.intersection([row['url'], base.doi(row), base.manuscript(row)]),
                   key+' prior version')
        bibliographic(key, row, md)
        tags[key] = topic
        raw[key] = row, filename, n
        more[key] = row
    base.check({base.doi(row) for row in more.values()} - {None} == set(md), 'unlinked DOI')
    base.check(Counter(i[:5] for i in more) == {'S2-11':40, 'S3-08':40}, 'allocation')
    chosen.update(more)
    base.distill(chosen)
    base.check(len(chosen) == 240 and len(raw) == 266, 'inventory')
    return raw, chosen, tags


def render(chosen, tags):
    html = base.page(chosen, tags)
    html = html.replace('160 работ для следующего пересмотра.',
                        '240 работ. Первая подборка охватывает все четыре стратегии. '
                        'Следующие 80 отмечены S2-11 и S3-08.')
    html = html.replace('>160 работ<', '>240 работ<')
    selector = '<label>Подборка<select id="wave"><option value="">Обе</option>' \
        '<option value="1">Первая · 160</option><option value="2">Вторая · 80</option></select></label>'
    html = html.replace('<label>Тема', selector+'\n<label>Тема')
    html = html.replace('const keep=box.id.startsWith(s)', '''const wave=box.id.split("-").length===3?"2":"1";
  const keep=(!el("wave").value||el("wave").value===wave)&&box.id.startsWith(s)''')
    base.check('const wave=' in html and 'id="wave"' in html and
               html.count('<details id=') == 240 and '160 работ' not in html, 'render')
    return html


def main(write=False):
    raw, chosen, tags = build()
    for name, value in [('next_registry.csv',base.index(raw, chosen, tags)),
                        ('next_catalog.html',render(chosen, tags))]:
        dest = base.HERE / name
        if write:
            dest.write_text(value)
        base.check(value == dest.read_text(), name)
    for s in ('S2-11','S3-08'):
        rows = [r for i, r in chosen.items() if i.startswith(s+'-')]
        print(s, len(rows), Counter(r['evidence'] for r in rows), sum(bool(base.doi(r)) for r in rows))
    print(len(chosen), 'из', len(raw), 'проверено')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    main(parser.parse_args().write)

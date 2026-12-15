"""Independent local scope/stop/metadata audit for S13; deliberately no networking."""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]


def inventory(rows):
    slots = [f'{year}Q{q}' for year in range(2019, 2013, -1) for q in range(4, 0, -1)]
    assert [r['slot'] for r in rows] == slots
    assert len({r['slot'] for r in rows}) == 24
    for r in rows:
        year, q = r['slot'].split('Q')
        code = year[2:]+'0'+q
        expected = f'https://www.dallasfed.org/-/media/Documents/research/surveys/des/{year}/{code}/des{code}.pdf'
        assert r['url'] == expected
        u = urlsplit(r['url'])
        assert u.hostname == 'www.dallasfed.org' and not u.query and not u.fragment
        if r['sha']:
            assert re.fullmatch('[0-9a-f]{64}', r['sha']) and int(r['pages']) > 0
        else:
            assert not r['pages'] and not r['date']
    assert sum(bool(r['sha']) for r in rows) == 16
    assert rows[16]['slot'] == '2015Q4' and rows[16]['status'] == '404'
    assert rows[17]['slot'] == '2015Q3' and rows[17]['status'] == 'ConnectionError'
    assert all(r['status'] == 'not_checked' and not r['sha'] for r in rows[18:])
    return {'slots': 24, 'pdf_sha': 16, 'status_counts': dict(Counter(r['status'] for r in rows)),
            'no_publication_admission': True}


def main():
    source = ROOT/'sources/S13_inventory.csv'
    rows = list(csv.DictReader(io.StringIO(source.read_text())))
    result = inventory(rows)
    result['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    repeat = ROOT/'sources/S13_independent.jsonl'
    if repeat.exists():
        raw = [json.loads(line) for line in repeat.read_text().splitlines() if line.strip()]
        # Inspect only metadata keys from our parser, never economic output.
        items = [r for r in raw if 'slot' in r and 'sha' in r and 'pages' in r]
        reference = {r['slot']: r for r in rows if r['sha']}
        assert [r['slot'] for r in items] == list(reference)[:len(items)]
        for r in items:
            s = reference[r['slot']]
            assert r['sha'] == s['sha'] and r['pages'] == int(s['pages'])
            assert r['created'] == s['created'] and r['modified'] == s['modified']
            assert r.get('admitted') is False
        result['repeat'] = f'{len(items)}_metadata_rows_match'
        result['remaining_pdf_not_independently_parsed'] = 16-len(items)
        assert len(items) == 2  # permitted repeat stopped at 2019Q2; no further requests
        assert items[0]['status'] == 'date_unconfirmed' and items[0]['release_dates'] == []
        q = items[1]
        assert q['status'] == 'dated' and q['release_dates'] == ['2019-09-25']
        assert q['quarters'] == ['2019Q3'] and q['next_release'] == ['2019-12-27']
        assert q['wti_pages'] == [1, 3, 9, 15] and q['revision_pages'] == [9]
    else:
        result['repeat'] = 'not_present'
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

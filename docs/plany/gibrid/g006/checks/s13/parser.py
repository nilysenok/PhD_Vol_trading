"""Independent pypdf metadata parser. No network, OCR, quotes or survey data output."""
import argparse
import hashlib
import io
import json
import re
import sys
from datetime import datetime

from pypdf import PdfReader

MONTHS = r'January|February|March|April|May|June|July|August|September|October|November|December'
DATE = re.compile(r'\b('+MONTHS+r')\s+(\d{1,2}),?\s+(20\d{2})\b', re.I)
QUARTER = re.compile(r'\b(first|second|third|fourth)\s+quarter\s+(20\d{2})\b', re.I)


def header(text):
    normalized = ' '.join(text.split())
    title = bool(re.search(r'Dallas\s*Fed\s*Energy\s*Survey', normalized, re.I))
    next_dates, dates = [], []
    for m in DATE.finditer(normalized):
        value = datetime.strptime(' '.join(m.groups()).title(), '%B %d %Y').date().isoformat()
        if re.search(r'next\s+release\s*:?\s*$', normalized[max(0, m.start()-30):m.start()], re.I):
            next_dates.append(value)
        else:
            dates.append(value)
    quarters = [(int(m[2]), ['first', 'second', 'third', 'fourth'].index(m[1].lower())+1)
                for m in QUARTER.finditer(normalized)]
    dates, quarters = sorted(set(dates)), sorted(set(quarters))
    if any(int(d[:4]) > 2019 for d in dates) or any(y > 2019 for y, _ in quarters):
        status = 'stop_post2019'
    elif not title:
        status = 'title_unconfirmed'
    elif len(dates) != 1:
        status = 'date_unconfirmed'
    elif len(quarters) != 1:
        status = 'quarter_unconfirmed'
    else:
        status = 'dated'
    return {'status': status, 'title': 'Dallas Fed Energy Survey' if title else '',
            'release_dates': dates, 'quarters': [f'{y}Q{q}' for y, q in quarters],
            'next_release': sorted(set(next_dates))}


def analyze_bytes(blob, expected_sha, slot):
    """Called on the same permitted bytes by the source coordinator, before any storage."""
    actual = hashlib.sha256(blob).hexdigest()
    if not re.fullmatch(r'201[4-9]Q[1-4]', slot):
        raise ValueError('slot outside permitted grid')
    if not re.fullmatch(r'[0-9a-f]{64}', expected_sha) or actual != expected_sha:
        raise ValueError('SHA mismatch; no PDF content parsed')
    if not blob.startswith(b'%PDF-'):
        raise ValueError('not PDF')
    reader = PdfReader(io.BytesIO(blob))
    meta = reader.metadata or {}
    result = {'slot': slot, 'sha': actual, 'pages': len(reader.pages),
              'created': str(meta.get('/CreationDate', '')),
              'modified': str(meta.get('/ModDate', '')),
              'metadata_quarters': header(str(meta.get('/Title', '')))['quarters']}
    if not reader.pages:
        return dict(result, status='no_pages')
    result.update(header(reader.pages[0].extract_text() or ''))
    if result['status'] != 'dated':
        result['admitted'] = False
        return result
    if result['quarters'] != [slot]:
        return dict(result, status='slot_mismatch', admitted=False)
    thematic = {'wti_pages': [], 'uncertainty_pages': [], 'revision_pages': []}
    fieldwork = []
    for number, page in enumerate(reader.pages, 1):
        text = ' '.join((page.extract_text() or '').split())
        if re.search(r'\bWTI\b|West Texas Intermediate', text, re.I):
            thematic['wti_pages'].append(number)
        if re.search(r'uncertainty|outlook', text, re.I):
            thematic['uncertainty_pages'].append(number)
        if re.search(r'corrected|correction|revised|revision', text, re.I):
            thematic['revision_pages'].append(number)
        # Dates only: never emit neighbouring survey responses or economic values.
        pattern = r'\bcollected\s+((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{1,2}\s*[–−-]\s*\d{1,2}(?:,?\s+20\d{2})?)'
        for m in re.finditer(pattern, text, re.I):
            fieldwork.append({'page': number, 'date_fragment': m[1]})
    result.update(thematic, fieldwork=fieldwork, admitted=False,
                  publication_version_proven=False)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sha', required=True)
    p.add_argument('--slot', required=True)
    a = p.parse_args()
    print(json.dumps(analyze_bytes(sys.stdin.buffer.read(), a.sha, a.slot), ensure_ascii=False))

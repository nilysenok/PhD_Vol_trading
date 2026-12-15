import hashlib
import io

import pytest
from pypdf import PdfWriter

from parser import analyze_bytes, header
from audit import inventory


def test_full_title_date_after_600():
    t = 'Dallas Fed Energy Survey ' + 'metadata ' * 100 + 'Third quarter 2019 September 25, 2019'
    h = header(t)
    assert h['status'] == 'dated' and h['release_dates'] == ['2019-09-25']


def test_next_release_is_not_actual_release():
    h = header('Dallas Fed Energy Survey Fourth Quarter 2019 December 27, 2019 Next release: March 25, 2020')
    assert h['status'] == 'dated' and h['next_release'] == ['2020-03-25']


def test_new_release_year_stops():
    assert header('Dallas Fed Energy Survey Fourth Quarter 2019 January 2, 2020')['status'] == 'stop_post2019'


def test_ambiguous_dates_unconfirmed():
    assert header('Dallas Fed Energy Survey Third Quarter 2019 September 25, 2019 September 26, 2019')['status'] == 'date_unconfirmed'


def test_no_release_inference_from_quarter():
    assert header('Dallas Fed Energy Survey Third Quarter 2019')['status'] == 'date_unconfirmed'


def test_footer_only_is_not_dated():
    assert header('Federal Reserve Bank of Dallas Dallas Fed Energy Survey Page 1 of 15')['status'] == 'date_unconfirmed'


def test_sha_gate():
    with pytest.raises(ValueError, match='SHA mismatch'):
        analyze_bytes(b'not PDF', '0'*64, '2019Q4')


def test_scope_gate():
    with pytest.raises(ValueError, match='outside permitted'):
        analyze_bytes(b'not PDF', '0'*64, '2020Q1')


def test_metadata_quarter_cannot_confirm_title():
    w = PdfWriter()
    w.add_blank_page(width=100, height=100)
    w.add_metadata({'/Title': 'Dallas Fed Energy Survey Third Quarter 2019'})
    stream = io.BytesIO()
    w.write(stream)
    blob = stream.getvalue()
    result = analyze_bytes(blob, hashlib.sha256(blob).hexdigest(), '2019Q3')
    assert result['status'] == 'title_unconfirmed' and result['metadata_quarters'] == ['2019Q3']
    assert result['admitted'] is False


def make_grid():
    out = []
    for y in range(2019, 2013, -1):
        for q in range(4, 0, -1):
            code = str(y)[2:]+'0'+str(q)
            row = dict(slot=f'{y}Q{q}', url=f'https://www.dallasfed.org/-/media/Documents/research/surveys/des/{y}/{code}/des{code}.pdf',
                       sha='a'*64, pages='1', date='', status='date_unconfirmed')
            out.append(row)
    for i, status in [(16, '404'), (17, 'ConnectionError')]+[(j, 'not_checked') for j in range(18, 24)]:
        out[i].update(sha='', pages='', status=status)
    return out


def test_complete_grid_and_stop():
    assert inventory(make_grid())['pdf_sha'] == 16


def test_foreign_url_rejected():
    rows = make_grid()
    rows[0]['url'] = rows[0]['url'].replace('dallasfed.org', 'example.org')
    with pytest.raises(AssertionError):
        inventory(rows)


def test_request_after_stop_rejected():
    rows = make_grid()
    rows[18].update(sha='b'*64, pages='1', status='date_unconfirmed')
    with pytest.raises(AssertionError):
        inventory(rows)

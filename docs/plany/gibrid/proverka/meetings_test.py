import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('meetings_independent',Path(__file__).with_name('meetings_parser.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ISIN='RU0007775219';PREF='RU0009046700';MAP={ISIN:'MTSS'}


def html(code='MEET',title='Уведомление о предстоящем корпоративном действии',datekey='Дата КД (план.)',date='20 июня 2019 г.',extra='',old=False):
    header='ISIN / Депозитарный код выпуска' if old else 'ISIN'
    value=ISIN+' / TEST/1' if old else ISIN
    return f'''<h1>{title}</h1><div class="post-date">01 июня 2019 г.</div><table>
    <tr><td>Реквизиты корпоративного действия</td></tr>
    <tr><td>Референс корпоративного действия</td><td>123</td></tr>
    <tr><td>Код типа корпоративного действия</td><td>{code}</td></tr>
    <tr><td>{datekey}</td><td>{date}</td></tr><tr><td>Дата фиксации</td><td>05 июня 2019 г.</td></tr>
    <tr><td>Информация о ценных бумагах</td></tr>
    <tr><td>Категория</td><td>{header}</td><td>Референс КД по ценной бумаге</td></tr>
    <tr><td>акции обыкновенные</td><td>{value}</td><td>123A</td></tr>
    <tr><td>акции привилегированные</td><td>{PREF}</td><td>123B</td></tr>
    {extra}</table>'''.encode()


def test_primary_code_not_related_meet_or_dividend_keyword():
    raw=html('DVCA',extra='<tr><td>Связанные корпоративные действия</td></tr><tr><td>MEET</td><td>456</td></tr>')
    assert a.parse(raw,1,MAP) is None
    assert a.parse(html('XMET'),2,MAP)['primary_code']==['XMET']


def test_meeting_and_record_dates_separate_next_day_known():
    p=a.parse(html(),1,MAP)
    assert p['planned_dates']==['2019-06-20'] and p['meeting_dates']==['2019-06-20']
    assert p['known_from_date']=='2019-06-02' and p['fixation_raw']==['05 июня 2019 г.']
    assert p['securities'][0]['target_ordinary'] and not p['securities'][1]['target_ordinary']
    assert p['message_function']=='not_explicit'


def test_old_combined_security_field_and_share_classes_retained():
    p=a.parse(html(old=True),1,MAP)
    assert p['securities'][0]['isin']==ISIN and p['securities'][0]['depository_code']=='TEST/1'
    assert p['securities'][0]['target_ordinary'] and p['securities'][1]['preferred']


def test_post_result_not_reconstructing_announcement():
    p=a.parse(html(title='Информация о прошедшем корпоративном действии',datekey='Дата КД (факт.)',extra='<tr><td>Результаты голосования</td></tr>'),1,MAP)
    assert p['retrospective'] and p['has_results'] and not p['planned_dates']
    assert 'retrospective_document_not_early_calendar' in p['flags']


def test_cancellation_distinguished_from_agenda_words_and_message_cancel():
    p=a.parse(html(title='Информация об отмене корпоративного действия',extra='<tr><td>Параметры отмены</td></tr><tr><td>Причина отмены</td><td>Отменено эмитентом</td></tr>'),1,MAP)
    assert p['cancellation_scope']=='event' and p['raw_cancellation_fields']
    q=a.parse(html(extra='<tr><td>Повестка дня</td></tr><tr><td>1</td><td>Отменить прошлое решение</td></tr>'),2,MAP)
    assert q['cancellation_scope']==''
    r=a.parse(html(title='Об отмене сообщения о собрании'),3,MAP);assert r['cancellation_scope']=='message'


def test_missing_invalid_multiple_dates_preserved_and_publication_conflict_flagged():
    p=a.parse(html(date='не определена'),1,MAP);assert 'missing_meeting_date' in p['flags']
    assert a.dates('31.02.2019')==[]
    p=a.parse(html(date='20.06.2019 или 21.06.2019'),1,MAP,{'publication_at_msk_candidates':['2019-06-02T10:00:00']})
    assert 'multiple_meeting_dates' in p['flags'] and 'body_index_publication_mismatch' in p['flags']
    assert p['known_from_date']=='2019-06-03'


def test_function_is_not_inferred_from_results_or_security_status():
    raw=html(extra='<tr><td>Статус</td><td>CANC отменено</td></tr>')
    p=a.parse(raw,1,MAP);assert p['cancellation_scope']==''
    assert p['status_raw']==[]
    raw=html().replace(b'<table>', '<table><tr><td>Функция сообщения:</td><td>Повторное сообщение</td></tr>'.encode(),1)
    assert a.parse(raw,1,MAP)['message_function']=='repeat'


def test_blank_layout_rows_do_not_erase_action_section_or_plain_isin_old_header():
    raw=html(old=True).replace('TEST/1'.encode(),b'').replace((ISIN+' / ').encode(),ISIN.encode())
    raw=raw.replace('<tr><td>Реквизиты корпоративного действия</td></tr>'.encode(),'<tr><td>Реквизиты корпоративного действия</td></tr><tr><td> </td></tr>'.encode())
    p=a.parse(raw,1,MAP);assert p['primary_code']==['MEET'] and p['reference']==['123']
    assert p['securities'][0]['isin']==ISIN and p['securities'][0]['target_ordinary']


def test_manifest_candidate_with_attachment_only_or_dvca_is_preserved_as_unconfirmed():
    raw='<h1>Предстоящее годовое общее собрание Сбербанка</h1><div class="post-date">13 мая 2015</div><a href="/upload/deposit/MEET.doc">Прилагается</a>'.encode()
    p=a.parse(raw,1,MAP,candidate=True)
    assert p['primary_code']==[] and p['meeting_dates']==[] and p['securities']==[]
    assert p['attachments']==['/upload/deposit/MEET.doc'] and 'missing_meeting_date' in p['flags']
    p=a.parse(html('DVCA'),2,MAP,candidate=True)
    assert p['primary_code']==['DVCA'] and 'primary_code_not_MEET_XMET' in p['flags']


def test_listing_hash_preserves_internal_newlines_before_normalization():
    import hashlib
    title='Уведомление о предстоящем\n         корпоративном действии'
    p=a.parse(html(title=title),1,MAP)
    assert p['listing_style_h1_sha256']==hashlib.sha256(title.encode()).hexdigest()
    assert p['listing_style_h1_sha256']!=p['title_sha256']


def test_post_meeting_quorum_cancellation_is_known_only_after_its_publication():
    raw=html(title='Об отмене корпоративного действия',date='30 июня 2022 г.').replace('01 июня 2019 г.'.encode(),'05 июля 2022 г.'.encode())
    p=a.parse(raw,1,MAP)
    assert p['cancellation_scope']=='event' and p['planned_dates']==['2022-06-30']
    assert p['known_from_date']=='2022-07-06' and 'meeting_before_known_day' in p['flags']


def test_unknown_meeting_date_label_and_recall_of_cancellation_require_review():
    p=a.parse(html(datekey='Дата КД (расч.)'),1,MAP)
    assert 'unhandled_meeting_date_label' in p['flags']
    q=a.parse(html(title='Отзыв сообщения об отмене корпоративного действия'),2,MAP)
    assert 'cancellation_recall_requires_manual_review' in q['flags']


def test_late_2025_financial_instrument_type_header_is_share_category():
    raw=html().replace('Категория'.encode(),'Тип фин.инструмента'.encode())
    p=a.parse(raw,1,MAP)
    assert p['securities'][0]['target_ordinary'] and p['securities'][1]['preferred']
    assert not p['securities'][1]['target_ordinary']

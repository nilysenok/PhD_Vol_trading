from pathlib import Path
import importlib.util
import pytest
s=importlib.util.spec_from_file_location('offers',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/offers_audit.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ISIN='RU0007775219'


def card(ident,date='17.02.2021 16:09:59'):
 return f'<div class="news-column-item"><div class="news-column-item-title">МТС ISIN {ISIN}</div><div class="news-column-item-date">{date}</div><a href="/news/{ident}/"></a></div>'


def test_index_uses_active_tab_and_exact_responsive_duplicates():
 html='<div class="news-tab active">'+card(1)+card(1)+'</div><div class="news-tab">'+card(2)+'</div>'
 rows,last=a.parse_index(html);assert len(rows)==1 and rows[0]['id']==1 and last==1
 assert rows[0]['dt']=='2021-02-17T16:09:59'
 conflict='<div class="news-tab active">'+card(1)+card(1,'18.02.2021 16:09:59')+'</div>'
 with pytest.raises(AssertionError,match='duplicate conflict'):a.parse_index(conflict)


def body(code='BIDS',status='Отмена',inside=True):
 return f'''<div class="post-date">17 февраля 2021</div><h1 class="post-title">МТС {ISIN}</h1>
 <div class="detail-news"><table><tr><td>Референс корпоративного действия</td><td>123</td></tr>
 <tr><td>Код типа корпоративного действия</td><td>{code}</td></tr>
 <tr><td>Статус обработки</td><td>{status}</td></tr>
 <tr><td>ISIN</td><td>{ISIN if inside else 'XS0000000000'}</td></tr></table></div>
 <table><tr><td>{ISIN}</td></tr></table>'''


def test_exact_isin_only_primary_tables_not_title_or_outer_table():
 assert a.parse_body(body(inside=False),{ISIN:'MTSS'})['isin']==[]
 p=a.parse_body(body(),{ISIN:'MTSS'})
 assert p['isin']==[ISIN] and p['code']==['BIDS'] and p['ref']==['123'] and p['body_date']=='2021-02-17'


def test_updates_cancellations_and_outcome_do_not_change_inclusion_fields():
 for status in ('Отмена','Отказ','Предварительная информация','Изменено','Завершено'):
  p=a.parse_body(body(status=status),{ISIN:'MTSS'})
  assert (p['code'],p['ref'],p['isin'])==(['BIDS'],['123'],[ISIN])
 #Other primary codes are surfaced instead of coerced to BIDS from title words.
 assert a.parse_body(body(code='XMET'),{ISIN:'MTSS'})['code']==['XMET']


def test_conflicting_primary_fields_remain_ambiguous():
 html=body().replace('</table>','<tr><td>Код типа корпоративного действия</td><td>TEND</td></tr></table>',1)
 assert a.parse_body(html,{ISIN:'MTSS'})['code']==['BIDS','TEND']

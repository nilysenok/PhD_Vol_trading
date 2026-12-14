"""Meaningful local-only parser checks: share classes, PIT dates and raw amounts."""
from pathlib import Path
import importlib.util
import pytest
spec=importlib.util.spec_from_file_location('region_independent',Path(__file__).with_name('region_parser2019.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def parsed(key):
 return a.parse_file(a.RAW/(str(key)+'.html'),a.index_records()[key],a.identities())


def test_isin_checksums():assert len(a.identities())==17


def test_sber_common_and_preferred_payment_blocks_are_not_combined():
 p=parsed(66297);assert len(p)==2
 assert [(r['security_code'],r['amount'],r['target_ordinary']) for r in p]==[('SBER/03','16',True),('SBERP/03','16',False)]
 assert all(r['record_date']=='2019-06-13' for r in p)


def test_interrao_fraction_keeps_raw_units_without_summing():
 p=parsed(66217);assert len(p)==2
 assert {r['security_code'] for r in p}=={'TECS/04','TECS/DR'}
 assert {r['amount'] for r in p}=={'0.1716355363985'}
 assert next(r for r in p if r['security_code']=='TECS/DR')['fraction_denominator_raw']=='100'


def test_meeting_fixation_is_not_dividend_record():
 p=parsed(66537);r=next(r for r in p if r['amount']=='19.98')
 assert a.date(r['fixation_date_raw'])=='2019-06-03'
 assert r['record_date']=='2019-07-09'
 assert r['body_publication_date']==r['publication_at_msk'][:10]
 assert r['known_from_date_conservative']>r['publication_at_msk'][:10]


def test_preferred_vtb_proposal_is_not_ordinary():
 p=parsed(67256)
 assert all(r['proposal_class']=='preferred' and 'proposal_preferred_excluded' in r['flags'] for r in p)


def test_mechel_explicit_ordinary_no_payment_is_preserved():
 p=parsed(66559)
 assert any(r['ordinary_no_payment'] and r['proposal_class']=='mixed' for r in p)


def test_cancellation_update_and_unstated_function():
 from collections import defaultdict
 assert a.message('Отмена корпоративного действия',defaultdict(list))[0]=='CANC'
 assert a.message('Изменения в порядке выплат',defaultdict(list))[0]=='REPL'
 assert a.message('Поступила информация о дивидендах',defaultdict(list))[0]=='not_explicit'


def test_old_document_attachment_not_treated_as_complete():
 path=a.RAW.parent/'2014/100360.html'
 p=a.parse_file(path,a.index_records(a.INDEX.parent/'2014')[100360],a.identities())
 assert p[0]['attachment_urls'].endswith('/upload/deposit/Sberbank_vozvrat.pdf')
 assert 'attachment_not_parsed' in p[0]['flags'] and not p[0]['target_ordinary']


def test_legacy_td_headers_and_combined_isin_column():
 path=a.RAW.parent/'2015/100740.html'
 p=a.parse_file(path,a.index_records(a.INDEX.parent/'2015')[100740],a.identities())
 assert len(p)==2 and all(r['ticker']=='IRAO' and r['target_ordinary'] for r in p)
 assert {r['security_code'] for r in p}=={'TECS/04','TECS/DR'}


def test_merged_table_sections_are_separated_before_payment_join():
 path=a.RAW.parent/'2017/104585.html'
 p=a.parse_file(path,a.index_records(a.INDEX.parent/'2017')[104585],a.identities())
 assert [(r['security_code'],r['amount'],r['target_ordinary']) for r in p]==[('SBER/03','6',True),('SBERP/03','6',False)]

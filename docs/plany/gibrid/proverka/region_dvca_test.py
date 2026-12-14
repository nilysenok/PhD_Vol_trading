"""Independent DVCA lifecycle checks, without forecasts or model metrics."""
from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).parent))
import region_dvca as a


@pytest.fixture(scope='module')
def rows():return a.build(range(2016,2022))[0]


def test_ordinary_unique_and_no_fractional_depot_duplicate(rows):
 assert len({(r['news_id'],r['isin']) for r in rows})==len(rows)
 assert all(r['isin'] in a.source.identities() and r['security_code']!='TECS/DR' for r in rows)


def test_new_message_can_cancel_underlying_CA(rows):
 for id in (71977,71979):
  r=next(r for r in rows if r['news_id']==id)
  assert r['formal_function']=='NEWM' and r['lifecycle_action']=='CANCEL_CA'
  assert r['nsd_type']=='CS391' and r['dps']=='' and r['record_date']=='2021-06-22'


def test_implicit_cancellation_detected_from_body_without_title():
 html='<p>CS391</p><table><tr><td>Функция сообщения:</td><td>Новое сообщение</td><td></td></tr></table>'
 r=a.lifecycle(html,'Поступила информация о корпоративном действии')
 assert r['formal_function']=='NEWM' and r['lifecycle_action']=='CANCEL_CA'
 assert r['lifecycle_evidence']=='body:CS391'


def test_repeat_payment_termination_does_not_cancel_original_dividend(rows):
 r=next(r for r in rows if r['news_id']==72387)
 assert r['formal_function']=='REPEAT' and r['lifecycle_action']=='STOP_PAYMENTS'
 assert not r['is_ca_cancelled_by_this_notice'] and r['payment_termination_notice']
 assert r['record_date']=='2018-07-07' and r['dps']=='0.0263335'
 for id in (120312,120567):
  r=next(r for r in rows if r['news_id']==id)
  assert r['lifecycle_action']=='STOP_REPEAT_PAYMENTS' and not r['is_ca_cancelled_by_this_notice']


def test_absent_cash_is_not_cancellation_and_not_filled(rows):
 r=next(r for r in rows if r['news_id']==102345)
 assert r['dps']=='' and r['record_date']=='2016-07-12'
 assert not r['is_ca_cancelled_by_this_notice']


def test_update_history_uses_strictly_prior_publications(rows):
 bykey={(r['news_id'],r['isin']):r for r in rows}
 for r in rows:
  if r['previous_observed_news_id']:
   old=bykey[(r['previous_observed_news_id'],r['isin'])]
   assert old['publication_at_msk']<r['publication_at_msk']
   assert old['ca_reference']==r['ca_reference']


def test_implicit_zero_dividend_is_kept_distinct_from_absent_amount(rows):
 r=next(r for r in rows if r['news_id']==68349)
 assert r['dps']=='0' and r['is_implicit_withdrawal']
 assert r['lifecycle_action']=='ZERO_DPS_WITHDRAWAL'
 assert r['cancelled_or_zeroed_by_this_notice'] and not r['is_ca_cancelled_by_this_notice']
 old=next(r for r in rows if r['news_id']==68340)
 assert old['dps']=='64.47'


def test_dps_correction_is_not_backdated(rows):
 old=next(r for r in rows if r['news_id']==66769)
 new=next(r for r in rows if r['news_id']==66770)
 assert old['dps']=='4011' and new['dps']=='40.11'
 assert old['publication_at_msk']<new['publication_at_msk']
 assert new['observed_known_fields_changed']=='dps'


def test_2022_phosagro_multiple_codes_keep_one_unscaled_amount():
 p=Path(__file__).with_name('region_DVCA_2022_2022.csv')
 if not p.exists():pytest.skip('Second completed table not generated yet')
 import csv,json
 rows=list(csv.DictReader(p.open()))
 r=next(r for r in rows if r['news_id']=='80079')
 assert r['security_code']=='FSAO/02' and r['dps']=='780'
 assert set(json.loads(r['security_codes_json']))=={'FSAO/02','FSAO/02/DR'}
 assert json.loads(r['fraction_denominators_by_code_json'])['FSAO/02/DR']=='3'
 assert len([r for r in rows if r['news_id']=='80079' and r['isin']=='RU000A0JRKT8'])==1


def test_2023_new_fraction_codes_use_regular_code_and_no_sum():
 p=Path(__file__).with_name('region_DVCA_2023_2023.csv')
 if not p.exists():pytest.skip('2023 table not generated yet')
 import csv,json
 rows=list(csv.DictReader(p.open()))
 for id,code,extra,amount in [('82871','RU000A0JPFP0','LSRG/DR','78'),('85257','RU000A0JKQU8','MAGT/DR','412.13')]:
  r=next(r for r in rows if r['news_id']==id)
  assert r['security_code']==code and r['dps']==amount
  assert set(json.loads(r['security_codes_json']))=={code,extra}
  assert json.loads(r['fraction_denominators_by_code_json'])[extra]=='5'


def test_2023_explicit_unknown_record_and_cancellations_are_preserved():
 p=Path(__file__).with_name('region_DVCA_2023_2023.csv')
 if not p.exists():pytest.skip('2023 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 r=next(r for r in rows if r['news_id']=='83150')
 assert r['record_date']=='' and r['dps']=='0.050254795'
 for id in ('83395','84443','84620'):
  r=next(r for r in rows if r['news_id']==id)
  assert r['lifecycle_action']=='CANCEL_CA' and r['nsd_type']=='CS391'
  assert r['dps']=='' and r['currency']==''


def test_2024_moex_cancel_does_not_invent_unknown_record():
 p=Path(__file__).with_name('region_DVCA_2024_2024.csv')
 if not p.exists():pytest.skip('2024 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 initial=next(r for r in rows if r['news_id']=='86446')
 cancel=next(r for r in rows if r['news_id']=='87048')
 assert initial['dps']=='17.35' and initial['record_date']==''
 assert cancel['record_date']=='' and cancel['dps']=='' and cancel['currency']==''
 assert cancel['lifecycle_action']=='CANCEL_CA' and cancel['formal_function']=='NEWM'


def test_2024_repeat_message_can_change_cash_without_backdating():
 p=Path(__file__).with_name('region_DVCA_2024_2024.csv')
 if not p.exists():pytest.skip('2024 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 old=next(r for r in rows if r['news_id']=='89946')
 new=next(r for r in rows if r['news_id']=='90462')
 assert old['dps']=='249' and new['dps']=='126'
 assert new['formal_function']=='REPEAT' and new['observed_known_fields_changed']=='dps'
 assert old['publication_at_msk']<new['publication_at_msk']


def test_2024_recall_of_cancellation_is_not_new_CA_cancellation():
 p=Path(__file__).with_name('region_DVCA_2024_2024.csv')
 if not p.exists():pytest.skip('2024 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 r=next(r for r in rows if r['news_id']=='87064')
 assert r['lifecycle_action']=='RECALL_CANCELLATION'
 assert r['formal_function']=='REPEAT' and r['is_cancellation_recalled']=='True'
 assert r['recalled_cancel_news_id']=='87060' and r['previous_nsd_message_no']=='94733546'
 assert r['dps']=='498' and r['record_date']=='2024-05-07'
 assert r['is_ca_cancelled_by_this_notice']=='False'


def test_2025_unknown_record_and_four_cancellations_are_preserved():
 p=Path(__file__).with_name('region_DVCA_2025_2025.csv')
 if not p.exists():pytest.skip('2025 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 r=next(r for r in rows if r['news_id']=='92102')
 assert r['record_date']=='' and r['dps']=='26.11'
 for id in ('90771','92099','93614','93676'):
  r=next(r for r in rows if r['news_id']==id)
  assert r['lifecycle_action']=='CANCEL_CA' and r['nsd_type']=='CS391'
  assert r['dps']=='' and r['currency']==''


def test_2025_vtbr_fraction_denominator_is_not_cash_multiplier():
 p=Path(__file__).with_name('region_DVCA_2025_2025.csv')
 if not p.exists():pytest.skip('2025 table not generated yet')
 import csv,json
 rows=list(csv.DictReader(p.open()))
 found=[r for r in rows if 'VTBR/04/DR' in r['security_codes_json']]
 assert found
 for r in found:
  assert r['security_code']=='VTBR/04' and r['dps']=='25.58'
  assert json.loads(r['fraction_denominators_by_code_json'])['VTBR/04/DR']=='10000'


def test_2025_termination_outside_tables_keeps_effective_date():
 p=Path(__file__).with_name('region_DVCA_2025_2025.csv')
 if not p.exists():pytest.skip('2025 table not generated yet')
 import csv
 rows=list(csv.DictReader(p.open()))
 for id,date in [('122748','2025-06-22'),('94026','2025-07-12')]:
  r=next(r for r in rows if r['news_id']==id)
  assert r['lifecycle_action']=='STOP_PAYMENTS'
  assert r['lifecycle_evidence']=='body:dividend_payment_termination;effective_from='+date
  assert r['is_ca_cancelled_by_this_notice']=='False'

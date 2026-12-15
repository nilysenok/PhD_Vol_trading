"""R22 document gate only: never opens a market source."""
from pathlib import Path
import csv
import hashlib
import json
import traceback

HERE = Path(__file__).resolve().parent
G006 = HERE.parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
EXPECTED = {
    'R22_FINAL_DRAFT.md': 'b4d1892d5be25cab2456297718277a2604bd5f61e2529b0619585d05cde59d05',
    'R22_S01_PROJECTION_LOCK.json': 'f6e14fc274655e7b68dfc630ad43e2d2769dd4835b0a06bab76a3923c152a3c4',
    'R22_SOURCE_LOCK.json': '518fbae549c73df4a6f3bc8a6ac9b4274f1dfb330406542a639415938f9d14db'}
NAMES = sorted('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())

def check():
    for name, digest in EXPECTED.items():
        assert sha(G006 / 'reserve' / name) == digest, 'registered document changed'
    card = (G006 / 'reserve/R22.md').read_text()
    assert all(v in card for v in EXPECTED.values()), 'registration references'
    assert 'M0 и M1' in card and 'история S не разрешена' in card
    projection = json.loads((G006 / 'reserve/R22_S01_PROJECTION_LOCK.json').read_text())
    source = json.loads((G006 / 'reserve/R22_SOURCE_LOCK.json').read_text())
    with (G006 / 'checks/r22p/signatures.csv').open() as stream:
        own = list(csv.DictReader(stream))
    seal = json.loads((G006 / 'checks/r22p/FROZEN_OWN.json').read_text())
    comparison = json.loads((G006 / 'checks/r22p/COMPARISON.json').read_text())
    own_sha = sha(G006 / 'checks/r22p/signatures.csv')
    assert comparison['status'] == 'PASS_EXACT'
    assert comparison['signatures_sha256'] == own_sha == seal['files']['signatures.csv']
    assert source['sha256_csv'] == projection['sha256_csv'] == own_sha
    assert source['rows'] == projection['rows'] == own
    assert len(own) == 34
    assert [(r['end'], r['ticker']) for r in own] == [(end, name) for end in ['2016-12-31', '2018-12-31'] for name in NAMES]
    assert source['card_sha256'] == EXPECTED['R22_FINAL_DRAFT.md']
    assert source['projection_lock_sha256'] == EXPECTED['R22_S01_PROJECTION_LOCK.json']
    assert source['path'] == '/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
    assert source['fields'] == ['ticker', 'date', 'rv']
    assert source['ordered_unique_key'] == ['ticker', 'date']
    assert source['schema'] == {'ticker': 'UTF-8 str', 'date': 'datetime64[ns] midnight, no timezone', 'rv': 'float64 finite nonnegative'}
    assert source['filters'] == [[["date", ">=", "2014-01-01"], ["date", "<=", end]] for end in ['2016-12-31', '2018-12-31']]
    result = {'status': 'PASS_M0_DOCUMENTARY', 'registered_documents': EXPECTED,
              'registration_sha256': sha(G006 / 'reserve/R22.md'),
              'independent_signature_rows': 34, 'all_independent_signatures_equal': True,
              'normalization': source['normalization'],
              'source_reopened': False, 'history_S': False, 'evaluation_E': False,
              'forecasts': 0, 'evaluations': 0}
    with (HERE / 'M0.json').open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print('PASS M0: approved document hashes, 34 independent signatures, projection schema and filters; no source access.')

if __name__ == '__main__':
    try:
        check()
    except BaseException:
        with (HERE / 'STOP_M0_INITIAL.txt').open('x') as stream:
            traceback.print_exc(file=stream)
        raise

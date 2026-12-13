"""Independent tests; synthetic CSV only. Run after parent's slot signal."""
import copy
import csv
import importlib.util
import hashlib
import os
from pathlib import Path
import pytest

def source_path(test_file, environ):
    override = environ.get('CELI17_MODULE')
    if override is not None:
        if not override.strip():
            raise ValueError('CELI17_MODULE opt-in must name an explicit file')
        return Path(override).expanduser().resolve(strict=True)
    return Path(test_file).resolve().parents[1] / 'scripts' / 'trend' / 'cel_celi17.py'


PATH = source_path(__file__, os.environ)
SOURCE_BYTES = PATH.read_bytes()
SOURCE_SHA256 = hashlib.sha256(SOURCE_BYTES).hexdigest()
expected = os.environ.get('CELI17_EXPECT_SHA256')
if expected is not None and SOURCE_SHA256 != expected:
    raise ValueError('tested source SHA256 differs from explicit expectation')
spec = importlib.util.spec_from_file_location('celi17_under_review', PATH)
C = importlib.util.module_from_spec(spec)
# Execute exactly the bytes whose hash was checked, without a second file read.
exec(compile(SOURCE_BYTES, str(PATH), 'exec'), C.__dict__)


def pair(num=121, raw_wr=49.75294117647059, active_wr=52.8625):
    raw = {'num': str(num), 'time': '2026-12-10 23:59:57',
           's3': 'S3-H1-N50+dv', 's4': 'S4-H4-p40+dv',
           'S3_wr': '53.15294117647059', 'S4_wr': str(raw_wr),
           'S3_ret': '1.0', 'S4_ret': '1.0'}
    base = {k: raw[k] for k in ('num', 'time', 's3', 's4')}
    base.update(mera_pair_k='0', planka_k='5')
    for s, sh, ret, dd, wr in [('S3', .915,16.733529,-11.327059,53.15294117647059),
                              ('S4', .982,16.814706,-9.658235,active_wr)]:
        for key, value in dict(sharpe=sh,ret_k=ret,dd=dd,wr_t=wr,
                               expo=40,tpy_k=10).items():
            base[f'{s}_{key}'] = str(value)
    cal = [dict(base, period=p) for p in ('2022_2026','2022_2025','2026')]
    # Nonannual fields in partial-year metadata are legitimately blank.
    for s in ('S3','S4'):
        cal[-1][f'{s}_sharpe'] = ''
        cal[-1][f'{s}_ret_k'] = ''
    return [raw], cal


def put(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


@pytest.fixture
def case(tmp_path, monkeypatch):
    raw, cal = pair()
    cel = tmp_path / 'cel'; cel.mkdir()
    put(cel/'vorota.csv',raw); put(cel/'vorota_k.csv',cal)
    monkeypatch.setattr(C,'CEL',cel)
    monkeypatch.setattr(C,'OUT',tmp_path/'report.md')
    return cel,raw,cal


def test_121_mean17_not_active_victory(case):
    cel,_,_ = case
    got = C.load_pairs(cel)[0]
    assert got['metrics']['S4'][3] == pytest.approx(49.75294117647059)
    assert got['active']['S4'] == pytest.approx(52.8625)
    assert got['lag'] == pytest.approx((52.2-49.75294117647059)/52.2)
    assert got['level'] == 4
    assert got['legacy'] == 0 and got['legacy_level'] == 5


def test_calendar_return_is_owner_rule_not_raw252(case):
    cel,_,_ = case
    p = C.load_pairs(cel)[0]
    assert p['metrics']['S3'][1] == pytest.approx(16.733529)
    assert p['metrics']['S4'][1] == pytest.approx(16.814706)
    assert p['lags']['S3'][1] == p['lags']['S4'][1] == 0
    assert C.TARGETS['S3'][1] == 16.4 and C.TARGETS['S4'][1] == 14.8


def test_all_eight_targets_required(case):
    cel,raw,cal = case
    raw[0]['S4_wr']='52.2'
    put(cel/'vorota.csv',raw)
    assert C.load_pairs(cel)[0]['level'] == 5
    for field in ('S4_sharpe','S4_ret_k','S4_dd'):
        q=copy.deepcopy(cal)
        q[0][field]={'S4_sharpe':'.91','S4_ret_k':'14.7','S4_dd':'-28.1'}[field]
        put(cel/'vorota_k.csv',q)
        assert C.load_pairs(cel)[0]['level'] < 5


@pytest.mark.parametrize('bad',['','nan','inf','-inf','oops'])
@pytest.mark.parametrize('field',['S4_wr','S4_sharpe','S4_ret_k','S4_dd','S4_wr_t'])
def test_bad_used_numbers_rejected(case,bad,field):
    cel,raw,cal=case
    if field=='S4_wr':
        raw[0][field]=bad;put(cel/'vorota.csv',raw)
    else:
        cal[0][field]=bad;put(cel/'vorota_k.csv',cal)
    with pytest.raises(ValueError): C.load_pairs(cel)


@pytest.mark.parametrize('kind',['raw_duplicate','calendar_duplicate','missing_period',
    'unknown_period','unknown_num','mismatch_s4','mismatch_time','missing_column',
    'negative_wr','above100_wr','positive_dd','bad_num','bad_name',
    'blank_time','bad_legacy','bad_level','duplicate_header','extra_cell','short_row'])
def test_structural_errors(case,kind):
    cel,raw,cal=case
    if kind=='raw_duplicate': raw.append(dict(raw[0]))
    if kind=='calendar_duplicate': cal.append(dict(cal[0]))
    if kind=='missing_period': cal.pop()
    if kind=='unknown_period': cal[0]['period']='2099'
    if kind=='unknown_num': cal[0]['num']='999'
    if kind=='mismatch_s4': cal[0]['s4']='S4-other+dv'
    if kind=='mismatch_time': cal[0]['time']='x'
    if kind=='missing_column':
        for r in raw: del r['S4_wr']
    if kind=='negative_wr': raw[0]['S4_wr']='-1'
    if kind=='above100_wr': raw[0]['S4_wr']='101'
    if kind=='positive_dd': cal[0]['S4_dd']='1'
    if kind=='bad_num': raw[0]['num']='1.0'
    if kind=='bad_name': raw[0]['s4']='S4-../../x'
    if kind=='blank_time': raw[0]['time']=' '
    if kind=='bad_legacy': cal[0]['mera_pair_k']='-1'
    if kind=='bad_level': cal[0]['planka_k']='6'
    put(cel/'vorota.csv',raw);put(cel/'vorota_k.csv',cal)
    if kind in ('duplicate_header','extra_cell','short_row'):
        path=cel/'vorota.csv'; lines=path.read_text().splitlines()
        if kind=='duplicate_header':
            h=lines[0].split(',');h[-1]=h[-2];lines[0]=','.join(h)
        if kind=='extra_cell': lines[1]+=',extra'
        if kind=='short_row': lines[1]=','.join(lines[1].split(',')[:-1])
        path.write_text('\n'.join(lines)+'\n')
    with pytest.raises(ValueError): C.load_pairs(cel)


def test_empty_and_missing_file(case):
    cel,_,_=case
    p=cel/'vorota.csv';p.write_text('')
    with pytest.raises(ValueError): C.load_pairs(cel)
    p.unlink()
    with pytest.raises(FileNotFoundError): C.load_pairs(cel)


def test_write_check_idempotent_and_inputs_unchanged(case):
    cel,_,_=case
    before={p.name:p.read_bytes() for p in cel.iterdir()}
    C.main(['--write']); first=C.OUT.read_bytes()
    C.main(['--check']);C.main(['--write'])
    assert C.OUT.read_bytes()==first
    assert {p.name:p.read_bytes() for p in cel.iterdir()}==before
    C.OUT.write_text('stale')
    with pytest.raises(SystemExit): C.main(['--check'])


def test_all_fenced_lines_at_most60(case):
    report=C.build_report(C.load_pairs(case[0]));inside=False
    for line in report.splitlines():
        if line.startswith('```'): inside=not inside
        elif inside: assert len(line)<=60, line
    assert not inside


def test_best_uses_original_and_dividend_pairs(case):
    cel,raw,cal=case
    r2,k2=pair(112,51.54,51.54)
    raw+=r2;cal+=k2
    r3,k3=pair(122,100,100)
    for row in r3+k3: row['s4']=row['s4'].replace('+dv','+exd')
    raw+=r3;cal+=k3
    put(cel/'vorota.csv',raw);put(cel/'vorota_k.csv',cal)
    assert C.best_pair(C.load_pairs(cel))['num']==112


@pytest.mark.parametrize('field',['S4_expo','S4_tpy_k'])
def test_negative_physical_summary_should_reject(case,field):
    """Independent requirement probe: impossible negative exposure/trade rate."""
    cel,_,cal=case;cal[0][field]='-1';put(cel/'vorota_k.csv',cal)
    with pytest.raises(ValueError): C.load_pairs(cel)

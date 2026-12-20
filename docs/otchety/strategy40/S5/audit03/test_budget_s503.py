"""Fresh toy receipts verify the aggregate limit, without any real report directory."""
import json
from types import SimpleNamespace
import pytest

from report03 import export
from study03 import strict,runner

M=export.MIB


def fixture(monkeypatch,folder,sizes,previous=6*M):
    modes=('cash','positive','matrix')
    assert set(sizes)==set(modes)
    def pair(k,num):
        stem=folder/(k+'_'+num)
        return stem.with_suffix('.jsonl'),stem
    def save(k,num,fields):
        raw=json.dumps(fields).encode()+b'\n'
        if num=='01':
            raw=json.dumps(dict(event='PUBLISHED',charged=fields['charged'])).encode()+b'\n'+raw
        pair(k,num)[0].write_bytes(raw)
        return export.digest(raw)
    old={k:save(k,'01',dict(event='ERROR' if k=='matrix' else 'SUCCESS',charged=previous)) for k in modes}
    new={k:save(k,'02',dict(event='SUCCESS',charged=sizes[k])) for k in modes}
    monkeypatch.setattr(runner,'journal',pair)
    monkeypatch.setattr(export,'journal',pair)
    monkeypatch.setattr(strict,'OLD',old)
    monkeypatch.setattr(export,'FIX',new)
    monkeypatch.setattr(export,'HOME',folder)
    monkeypatch.setattr(export,'TEMP',folder)
    monkeypatch.setattr(export,'source',lambda *args:{})
    monkeypatch.setattr(export.shutil,'disk_usage',lambda *args:SimpleNamespace(free=5000*M))


def test_full_aggregate_exact_amount(tmp_path,monkeypatch):
    sizes=dict(cash=1835008,positive=1957888,matrix=2269184)
    fixture(monkeypatch,tmp_path.resolve(),sizes,previous=6062080)
    for k in sizes:
        assert strict.prior(k,'02')+sizes[k]==13172736


@pytest.mark.parametrize('which',['cash','positive','matrix'])
def test_non_cash_sibling_can_also_exceed_aggregate_limit(tmp_path,monkeypatch,which):
    # 6+1 MiB old and overhead, 41 MiB between the three new pairs. Then one byte extra.
    sizes=dict(cash=10*M,positive=15*M,matrix=16*M)
    sizes[which]+=1
    fixture(monkeypatch,tmp_path.resolve(),sizes)
    with pytest.raises(ValueError,match='study reserve'):
        export.run('cash','01')
    assert not (tmp_path/'published503_cash_01').exists()
    assert json.loads((tmp_path/'published503_cash_01.jsonl').read_text().splitlines()[-1])['event']=='ERROR'


def test_exact_limit_accepted(tmp_path,monkeypatch):
    fixture(monkeypatch,tmp_path.resolve(),dict(cash=10*M,positive=15*M,matrix=16*M))
    export.run('cash','01')
    assert json.loads((tmp_path/'published503_cash_01.jsonl').read_text().splitlines()[-1])['event']=='SUCCESS'

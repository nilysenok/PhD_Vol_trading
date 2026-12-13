"""AM-SYN, тестировщик (Y.G1–Y.G3): CLI-проверки листа ловят мутации боевым путём (№ 182 в), только читают (AM-M8).
Мутации: AM-M14 (проверка минует `am_walk.walk`), AM-M6 (детектор «закрыто + 1» слепой), AM-M8 (`--check` пишет файл).
Подмены — monkeypatch (возвращаются сами); боевой CHECKPOINT и `data/` не пишутся (хэши до и после сверяются здесь же)."""
import hashlib
import os
from pathlib import Path

import pytest

import test_s18_am_walk_h as H
from models_v2.s18 import am_syn as AS
from models_v2.s18 import am_syn_chk as K
from models_v2.s18 import am_walk as AW
from models_v2.s18 import r_loss as RL

_walk0, _pool0 = AW.walk, RL.pool_of
ROOT = AS.ROOT


def snapshot() -> dict:
    # CHECKPOINT и S_AM_SYN.csv здесь не сверяются: их может писать `am_syn --write` параллельно (дирижёр); их хэши до/после сверяет `K.run` внутри каждой CLI-проверки
    files = [ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
    h = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}
    h["AM_dir"] = str(sorted(p.name for p in (ROOT / "data/regen/harj_struct/AM").iterdir()))
    return h


@pytest.fixture(autouse=True)
def readonly_watch():
    before = snapshot()
    yield
    assert snapshot() == before, "тест изменил боевые файлы"


def test_walk_check_is_ok_and_prints_106_and_75(capsys):
    assert AW.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "переоценок 106" in out and out.count("активных месяцев 75, с 2020-08-03") == 4 and "--check: ok" in out


def test_iso_check_is_ok():
    assert AS.main(["--check-iso"]) == 0


SLOW = pytest.mark.skipif(os.environ.get("AM_SLOW") != "1", reason="~3 мин на проверку; включается AM_SLOW=1 (хук остановки ограничен 300 с)")


@SLOW
def test_pit_check_honest_ok_and_counts_walk_calls(capsys):
    assert AW.main(["--check-pit"]) == 0
    out = capsys.readouterr().out
    assert "--check-pit: ok" in out and "вызовов walk" in out


@SLOW
def test_mutation_check_bypassing_walk_is_caught(monkeypatch):
    """AM-M14: проверка считает месяцы напрямую функцией `_walk0` (не через атрибут `am_walk.walk`) — счётчик вызовов нулевой."""
    monkeypatch.setattr(K, "_all", lambda y, kinds=AW.KINDS: {k: _walk0(k, AW.ctx(k, y)) for k in kinds})
    bad = K.check_pit()
    assert any("не боевой путь" in b for b in bad)


@SLOW
def test_mutation_blind_closed_plus_one_detector_is_flagged(monkeypatch):
    """AM-M6: «мутант» пула, не меняющий пул (слепая подмена), обязан быть замечен самой проверкой как неловимый."""
    monkeypatch.setattr(K, "_pool_plus1", lambda arch, D, x, a: _pool0(arch, D, x, a))
    bad = K.check_pit()
    assert any("AM-M6" in b and "не ловится" in b for b in bad)


def test_mutation_check_that_writes_a_file_is_caught(monkeypatch, tmp_path):
    """AM-M8 (№ 123): `--check` пишет файл — обёртка `run` сверяет хэши до и после и падает."""
    f = tmp_path / "watched.json"
    f.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(K, "WATCH", [f])
    assert K.run(lambda: [], "ok") == 0
    assert K.run(lambda: (f.write_text('{"a": 1}', encoding="utf-8"), [])[1], "writes") == 1


def test_forbidden_outputs_make_check_fail(monkeypatch, tmp_path):
    """Допуск до регистрации: выход прогноза AM существует — проверка FAIL."""
    f = tmp_path / "am.parquet"
    f.write_bytes(b"x")
    monkeypatch.setattr(K, "FORBIDDEN", [f])
    assert K.run(lambda: [], "x") == 1


def test_syn_check_without_csv_is_a_failure_and_with_csv_ok(monkeypatch, tmp_path):
    assert (AS.main(["--check"]) == 0) == AS.CSV.exists()
    monkeypatch.setattr(AS, "CSV", tmp_path / "absent.csv")
    assert K.check_syn() and AS.main(["--check"]) == 1


def test_usage_on_bad_args():
    assert AW.main([]) == 2 and AW.main(["--write"]) == 2 and AS.main(["--nope"]) == 2


def test_no_ctx_call_without_explicit_rv_in_syn_modules():
    """AST: `W.ctx(kind)` без rv в модулях синтетики — чтение реальной RV (Y.G3)."""
    import ast
    for f in ("am_syn.py", "am_syn_chk.py"):
        tree = ast.parse((Path(AS.__file__).parent / f).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "ctx" and getattr(getattr(n.func, "value", None), "id", "") == "W":
                assert len(n.args) + len(n.keywords) >= 2, "%s:%d" % (f, n.lineno)

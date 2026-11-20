"""E1T, G7, G9, G10: сеть (пустой ответ, обрыв, мусор, обрыв 2-й страницы, NaN, повторы begin), повторы/пауза/хост, переиспользование старых загрузчиков, неизменность старых файлов. Сеть подменена."""
import ast
import datetime as dt
import json
import time
import urllib.request

import pandas as pd
import pytest

import fwd2_helpers as H
from fwd2_helpers import HM, L, S, X, net_guard  # noqa: F401

DAYS = [dt.date(2026, 11, d) for d in (11, 12, 13, 16, 17, 18)]            # 6 × 84 = 504 бара на инструмент → две страницы
NOW = HM(dt.date(2026, 11, 19), "00:30")


def run(tmp, w, **kw):
    return H.go(tmp, w, DAYS[0], DAYS[-1], NOW, **kw)


def test_two_pages_fetched_and_recorded_in_manifest(tmp_path):
    log = []
    r = run(tmp_path, H.world(DAYS), get=H.fake_get(H.world(DAYS), log))
    assert not r["failed"] and len(r["written"]) == 3 * 6 * 2
    assert sorted({int(u.split("start=")[1].split("&")[0]) for u in log}) == [0, 500]
    rs = [json.loads(x) for x in (tmp_path / "fwd2" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {x["pages"] for x in rs} == {2} and sum(x["rows"] for x in rs if x["kind"] == "full") == 3 * 504


@pytest.mark.parametrize("kind", ["raise_first", "raise_second", "garbage", "garbage_second", "no_candidates"])
def test_broken_instrument_not_written_at_all_others_written_nothing_substituted(tmp_path, kind):
    w = H.world(DAYS)

    def hook(secid, start, url):
        if secid != "AFLT":
            return None
        if kind == "raise_first" or (kind == "raise_second" and start == 500):
            raise RuntimeError("обрыв")
        if kind == "garbage" or (kind == "garbage_second" and start == 500):
            return "<html>502 Bad Gateway</html>"
        if kind == "no_candidates":
            return json.dumps({"error": "x"})
    r = run(tmp_path, w, get=H.fake_get(w, hook=hook))
    assert list(r["failed"]) == ["AFLT"]
    out = tmp_path / "fwd2"
    assert not (out / "AFLT").exists() and not list(out.rglob("AFLT*"))             # ни одного дня обрывного инструмента, ни частичного
    assert sorted({p.split("/")[0] for p in H.parquets(out)}) == ["IMOEX", "SBER"] and len(H.parquets(out)) == 2 * 6 * 2
    assert H.fails(out) == [] and all(json.loads(x)["secid"] != "AFLT" for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines())


def test_empty_answer_writes_nothing_and_no_fill(tmp_path):
    w = {s: df.iloc[0:0] for s, df in H.world(DAYS).items()}
    r = run(tmp_path, w)
    assert r["written"] == [] and r["failed"] == {} and H.parquets(tmp_path / "fwd2") == []


def test_instrument_lacking_one_day_is_not_filled_from_neighbours(tmp_path):
    w = H.world(DAYS)
    w["AFLT"] = w["AFLT"][w["AFLT"]["begin"].dt.date != DAYS[2]].reset_index(drop=True)
    r = run(tmp_path, w)
    out = tmp_path / "fwd2"
    assert not list(out.glob("AFLT/AFLT_%s_*" % DAYS[2])) and len(list(out.glob("AFLT/*"))) == 5 * 2 and len(list(out.glob("SBER/*"))) == 12
    assert H.fails(out) == [] and not r["failed"]


def test_gap_inside_day_written_as_is_without_fill(tmp_path):
    w = H.world(DAYS)
    w["SBER"] = w["SBER"][w["SBER"]["begin"] != pd.Timestamp("%s 12:00" % DAYS[0])].reset_index(drop=True)
    run(tmp_path, w)
    f = pd.read_parquet(X.day_path(tmp_path / "fwd2", "SBER", DAYS[0], "full"))
    assert len(f) == 83 and (f["begin"] != pd.Timestamp("%s 12:00" % DAYS[0])).all()


@pytest.mark.parametrize("what", ["nan", "dup"])
def test_nan_prices_or_duplicate_begin_refused_whole_run_nothing_written(tmp_path, what):
    w = H.world(DAYS)
    df = w["AFLT"]
    if what == "nan":
        df.loc[df["begin"] == pd.Timestamp("%s 11:00" % DAYS[1]), "close"] = float("nan")
    else:
        w["AFLT"] = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    with pytest.raises(X.Refusal, match="пропуски|повторы"):
        run(tmp_path, w)
    assert H.parquets(tmp_path / "fwd2") == [] and not (tmp_path / "fwd2" / "manifest.jsonl").exists()


def test_get_text_retries_at_most_three_pause_and_plain_get(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"a": 1}'

    def urlopen(req, timeout=None):
        calls.append(req)
        if len(calls) < 3:
            raise OSError("обрыв")
        return Resp()
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert S.get_text("https://iss.moex.com/iss/x.json") == '{"a": 1}' and len(calls) == 3
    assert sleeps[-1] >= 0.3 and all(isinstance(c, str) and c.startswith("https://iss.moex.com/") for c in calls)   # строка = GET; без объекта Request с данными/заголовками ключа
    calls.clear()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (calls.append(1), (_ for _ in ()).throw(OSError("x")))[1])
    with pytest.raises(RuntimeError):
        S.get_text("https://iss.moex.com/iss/x.json")
    assert len(calls) == 3                                           # не более трёх попыток


def test_all_requests_are_get_to_iss_without_key_and_default_get_is_the_old_one(tmp_path):
    log = []
    run(tmp_path, H.world(DAYS), get=H.fake_get(H.world(DAYS), log))
    assert log and all(u.startswith("https://iss.moex.com/iss/") for u in log)
    assert not any(k in u.lower() for u in log for k in ("key", "token", "auth", "password", "apikey"))
    assert any("/index/securities/IMOEX/" in u for u in log) and any("/boards/TQBR/securities/SBER/" in u for u in log)
    assert L.run.__defaults__[2] is S.get_text and S.PAUSE >= 0.3 and S.TRIES <= 3


def test_reuse_and_lists_static():
    assert X.S is __import__("fwd_sber_m10") and X.M is __import__("fwd_mkt_m10")
    assert X.INSTRUMENTS == ("SBER",) + X.M.INSTRUMENTS and len(X.INSTRUMENTS) == 18 and X.M.INSTRUMENTS[-1] == "IMOEX" and len(set(X.INSTRUMENTS)) == 18
    for f in ("fwd2_m10.py", "fwd2_m10_io.py", "fwd2_m10_check.py"):
        src = (H.SRC / f).read_text(encoding="utf-8")
        tree = ast.parse(src)
        mods = {n.module if isinstance(n, ast.ImportFrom) else a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
        assert not mods & {"requests", "urllib", "urllib.request", "http", "http.client", "socket", "httpx", "aiohttp"}, (f, mods)   # сеть — только через импорт старых загрузчиков
        assert len(src.splitlines()) <= 200


@pytest.fixture(scope="module", autouse=True)
def old_untouched():
    """Старые загрузчики и data/fwd/* не изменены прогоном модуля (снимок sha+mtime до/после, G10)."""
    paths = sorted(H.SRC.glob("fwd_*.py"))
    assert any(p.name == "fwd_sber_m10.py" for p in paths)
    a, b = H.snap(H.ROOT / "data/fwd"), {p.name: p.read_bytes() for p in paths}
    yield
    assert a == H.snap(H.ROOT / "data/fwd") and b == {p.name: p.read_bytes() for p in paths}

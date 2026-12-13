"""Тестировщик E1T (Ж-302): помощники для `tests/test_fwd2_m10*.py` (тестов здесь нет).
Загрузчик `scripts/dannye/fwd2_m10*.py` грузится из дерева; при `FWD2T_MUT_DIR` — из каталога копий-мутантов (вне дерева, имена те же).
Сеть подменена функцией `get` (`fake_get`); `urllib.request.urlopen` в тестах запрещён (сторож в conftest-фикстуре тестов). Все записи — в tmp-каталог."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts/dannye"
MUT = os.environ.get("FWD2T_MUT_DIR")
sys.path.insert(0, str(SRC))                                   # старые загрузчики fwd_sber_m10 / fwd_mkt_m10 — всегда из дерева


def _load(name):
    """Модуль загрузчика — явно из дерева или из каталога мутанта (старые загрузчики сами меняют sys.path — по пути не полагаемся)."""
    spec = importlib.util.spec_from_file_location(name, Path(MUT or SRC) / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


X = _load("fwd2_m10_io")
C = _load("fwd2_m10_check")
L = _load("fwd2_m10")
for _m in (L, C, X):
    assert Path(_m.__file__).parent == Path(MUT or SRC), (_m.__file__, MUT)
assert L.X is X and sys.modules["fwd2_m10_check"] is C
S, M = X.S, X.M
PAGE = 500
SEC3 = ("SBER", "AFLT", "IMOEX")
D1, D2 = dt.date(2026, 11, 11), dt.date(2026, 11, 12)
HM = lambda day, hm: dt.datetime.fromisoformat("%s %s" % (day.isoformat(), hm))  # noqa: E731


def day_bars(day: dt.date, secid: str = "SBER", evening: bool = True, no_1840: bool = False) -> pd.DataFrame:
    """Бары дня в типах загрузчика: 10:00…18:50 (54) и вечер 19:00…23:50 (30)."""
    t = list(pd.date_range("%s 10:00" % day, periods=54, freq="10min"))
    if evening:
        t += list(pd.date_range("%s 19:00" % day, periods=30, freq="10min"))
    if no_1840:
        t = [x for x in t if x != pd.Timestamp("%s 18:40" % day)]
    r = np.random.default_rng(day.toordinal() * 7 + sum(map(ord, secid)))
    o = 100 + r.random(len(t))
    df = pd.DataFrame({"begin": pd.DatetimeIndex(t).astype("datetime64[ms]"), "open": o, "high": o + 1.0, "low": o - 1.0, "close": o + 0.5,
                       "volume": r.integers(1, 1000, len(t)).astype("int64"), "value": o * 100.0})
    return df[S.COLS]


def world(days, secids=SEC3, **kw) -> dict:
    return {s: pd.concat([day_bars(d, s, **kw) for d in days], ignore_index=True) for s in secids}


def to_json(df: pd.DataFrame) -> str:
    cols = ["open", "close", "high", "low", "value", "begin", "volume"]
    data = [[None if (isinstance(v, float) and v != v) else (v.strftime("%Y-%m-%d %H:%M:%S") if k == "begin" else (int(v) if k == "volume" else float(v)))
             for k, v in zip(cols, row)] for row in df[cols].itertuples(index=False)]
    return json.dumps({"candles": {"columns": cols, "data": data}})


def fake_get(w: dict, log=None, hook=None):
    """Подменённый ISS: страницы по 500, from/till — по дате (включительно). hook(secid, start, url) -> текст | None | исключение."""
    def get(url):
        if log is not None:
            log.append(url)
        secid = re.search(r"securities/(\w+)/candles", url).group(1)
        a, b = re.search(r"from=([\d-]+)&till=([\d-]+)&start=(\d+)", url).group(1, 2), int(re.search(r"start=(\d+)", url).group(1))
        if hook is not None:
            r = hook(secid, b, url)
            if r is not None:
                return r
        df, d = w[secid], w[secid]["begin"].dt.strftime("%Y-%m-%d")
        return to_json(df[(d >= a[0]) & (d <= a[1])].iloc[b:b + PAGE])
    return get


def nofwd(tmp: Path):
    return lambda secid: tmp / "nofwd" / ("%s.parquet" % secid)


def fwd_files(tmp: Path, w: dict):
    """Эталон раунда Ж-248 во временном каталоге (данные перекрытия): возвращает функцию путь(secid)."""
    d = tmp / "fwd_ref"
    d.mkdir(exist_ok=True)
    for s, df in w.items():
        df.astype({"begin": "datetime64[ms]"}).to_parquet(d / ("%s.parquet" % s), index=False)
    return lambda secid: d / ("%s.parquet" % secid)


def go(tmp, w, frm, till, now, **kw):
    kw.setdefault("secids", SEC3)
    kw.setdefault("fwd", nofwd(tmp))
    kw.setdefault("get", fake_get(w))
    return L.run(frm, till, now=now, out=tmp / "fwd2", **kw)


def snap(root: Path, lock: bool = True) -> dict:
    """Снимок дерева: путь -> (sha256, mtime_ns); каталоги — (None, None). Сверка до/после (класс № 204 г).
    lock=False — без `.lock` (писатель законно перезаписывает пустой файл замка; `--check` его не трогает и сверяется с lock=True)."""
    out = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not lock and p.name == ".lock":
            continue
        out[str(p.relative_to(root))] = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) if p.is_file() else (None, None)
    return out


@pytest.fixture(autouse=True)
def net_guard(monkeypatch):
    """Тест в сеть не ходит: любой реальный urlopen — падение; боевой data/fwd2 тестом не создаётся и не меняется (снимок до/после)."""
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("тест попытался выйти в сеть: %r" % (a[:1],))
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    before = snap(ROOT / "data/fwd2")
    yield
    assert snap(ROOT / "data/fwd2") == before, "тест тронул боевой data/fwd2"


def parquets(out: Path) -> list:
    return sorted(str(p.relative_to(out)) for p in out.rglob("*.parquet")) if out.exists() else []


def fails(out: Path, fwd=None) -> list:
    return [r for r in C.check(out, fwd or (lambda s: out / "nofwd" / s)) if r[2] == "FAIL"]

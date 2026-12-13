"""S-AL-REG, тестировщик: общие помощники (тестов здесь нет). Всё через tmp_path: боевые ALL_TRIALS.csv, CHECKPOINT.json, rck.parquet и data/regen/harj_struct/AL/ не пишутся
(фикстура `untouched` сверяет sha боевых файлов и состав каталога AL до и после каждого теста). Мутанты — копии исходника модуля с одной правкой в tmp_path (`mutant`).
API автора — по образцу am_reg (S_AL_SPEC разд. 7, 8): `register(now, trials, <каталог выходов>, ckpt, spec)`, `check(trials, <каталог>, ckpt, spec) -> list`, `KEY`, `SYN`, `IDS`, `ROWS`, `ROWS_NO`, `AL_DIR`."""
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import al_reg as G

IDS = ("S-AL", "S-ALT", "S-ALP", "S-ALO", "S-ALOT")
OUTS = ("al.parquet", "alt.parquet", "alp.parquet", "alo.parquet", "alot.parquet")
HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "14.11.2026 14:30:00"
NOT_RUN = "не запускалось: допуск AL-SYN не пройден (Ж-270)"
NOTE = "предложено после диагностики AMD (Ж-269), Ж-270"
SYN_OK = dict(admitted=True, written_at="14.11.2026 14:00:00")
SYN_NO = dict(admitted=False, written_at="14.11.2026 13:13:21")
SYN_OLD = dict(admitted=True, written_at="01.01.2026 00:00:00")
TUNE = dict(R=64, n1_ok=True, n2=dict(passed=True), written_at="14.11.2026 12:00:00")
ORIG_CHECK, ORIG_REQUIRE = G.check, getattr(G, "require", None)
_N = itertools.count()
DIRKW = next(n for n in inspect.signature(G.register).parameters if n.endswith("dir"))     # имя параметра каталога выходов (al_dir)


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(root) -> dict:
    return {str(p): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _state():
    d = G.AL_DIR
    return [sha(p) for p in (G.TRIALS, G.CKPT) if p.exists()], sorted(p.name for p in d.glob("*")) if d.is_dir() else []


@pytest.fixture(autouse=True)
def untouched():
    before = _state()
    yield
    assert _state() == before, "боевые файлы или каталог AL изменены тестом"


def dump(c, k):
    Path(c).write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tp, n=877, nw=3459, syn=SYN_OK, tune=TUNE, head=HEAD):
    """База N — `S.TA.registered` (максимум; S.IV меньше, S.AM.registered = n_base при AM-DEC-0)."""
    tp.mkdir(parents=True, exist_ok=True)
    t, c, s, d = tp / "ALL_TRIALS.csv", tp / "CHECKPOINT.json", tp / "SPEC.md", tp / "AL"
    t.write_text(head, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = {"S.IV.registered": dict(n=873, n_wide=3451), "S.AM.registered": dict(n=873, n_wide=3451), "S.TA.registered": dict(n=n, n_wide=nw), "x": 1}
    if syn is not None:
        k["S.AL.SYN"] = dict(syn)
    if tune is not None:
        k["S.AL.TUNE"] = dict(tune)
    dump(c, k)
    return t, c, s, d


def call(m, fn, t, c, d, s, **kw):
    return getattr(m, fn)(trials=t, ckpt=c, spec=s, **{DIRKW: d}, **kw)


def reg(tp, m=G, **kw):
    t, c, s, d = setup(tp, **kw)
    call(m, "register", t, c, d, s, now=NOW)
    return t, c, s, d


def chk(m, t, c, d, s) -> list:
    return call(m, "check", t, c, d, s)


def key(c):
    return json.loads(Path(c).read_text(encoding="utf-8"))[G.KEY]


def refusal_problems(m, tp, case) -> list:
    """Отказ регистрации обязан быть ДО первой записи: реестр, CHECKPOINT и дерево побайтно те же (№ 30, 174; AL-M13)."""
    t, c, s, d = setup(tp, syn=None if case == "no_syn" else SYN_OK, tune=None if case == "no_tune" else TUNE)
    if case.startswith("parquet_"):
        d.mkdir()
        (d / case[len("parquet_"):]).write_bytes(b"x")
    elif case == "dup_id":
        t.write_text(t.read_text(encoding="utf-8") + "S-ALO,имя,ф,п,с,10.11.2026 04:21:03\n", encoding="utf-8")
    elif case == "key_exists":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.KEY] = dict(n=1, n_wide=1)
        dump(c, k)
    elif case == "bad_format":
        c.write_text(json.dumps(json.loads(c.read_text(encoding="utf-8"))), encoding="utf-8")
    elif case == "no_base":
        dump(c, {"S.AL.SYN": dict(SYN_OK), "S.AL.TUNE": dict(TUNE), "x": 1})
    before = snap(tp)
    try:
        call(m, "register", t, c, d, s, now=NOW)
    except SystemExit:
        return ["файлы изменены до отказа"] * (snap(tp) != before)
    except Exception as e:
        return ["не SystemExit: %r" % e]
    return ["регистрация допущена: %s" % case]


def mutant(mod, tp, *pairs):
    """Копия исходника модуля с правками (old → new; old обязан встретиться ровно один раз)."""
    src = Path(mod.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, "мутация не применилась: %r" % old
        src = src.replace(old, new)
    Path(tp).mkdir(parents=True, exist_ok=True)
    p = Path(tp) / ("mut%d.py" % next(_N))
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("al_mut_%d" % next(_N), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cli(args, t, c, d):
    env = dict(os.environ, AL_TRIALS=str(t), AL_CKPT=str(c), AL_DIR=str(d))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.al_reg", *args], cwd=str(G.ROOT), env=env, capture_output=True, text=True)

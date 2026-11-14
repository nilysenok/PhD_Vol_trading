"""S-AC-REG, тестировщик: общие помощники (тестов здесь нет). Всё через tmp_path: боевые ALL_TRIALS.csv, CHECKPOINT.json, rck.parquet и data/regen/harj_struct/AC/ не пишутся
(фикстура `untouched` сверяет sha боевых файлов и состав каталога AC до и после каждого теста; идёт боевой допуск AC-SYN). Мутанты — копии исходника модуля с одной правкой в tmp_path (`mutant`).
API автора: `register(now, trials, ac_dir, ckpt, spec)`, `check(trials, ac_dir, ckpt, spec) -> list`, `branch(cp)`, `KEY`, `OR`, `TUNE`, `FREEZE`, `SYN`, `IDS` (4 строки), `AC_DIR`."""
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import ac_reg as G

IDS = ("S-AC", "S-ACT", "S-ACP", "S-ACO")
OUTS = ("ac.parquet", "act.parquet", "acp.parquet", "aco.parquet")
HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "14.11.2026 18:00:00"
NOTE = "предложено после результатов AL (Ж-270, AL-DEC-0д), Ж-271"
NOT_RUN = {"syn": "не запускалось: допуск AC-SYN не пройден (Ж-271)", "or": "не запускалось: предпроверка AC-OR не пройден (Ж-271)"}
OR_OK = dict(verdict="годен", written_at="14.11.2026 12:00:00")
OR_NO = dict(verdict="не годен", written_at="14.11.2026 12:00:00")
TUNE = dict(R=64, n1_ok=True, written_at="14.11.2026 13:00:00")
FREEZE = dict(commit="abc123", written_at="14.11.2026 14:00:00")
SYN_OK = dict(admitted=True, written_at="14.11.2026 17:00:00")
SYN_NO = dict(admitted=False, written_at="14.11.2026 17:00:00")
_N = itertools.count()


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(root) -> dict:
    return {str(p): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _state():
    d = G.AC_DIR
    return [sha(p) for p in (G.TRIALS, G.CKPT) if p.exists()], sorted(p.name for p in d.glob("*")) if d.is_dir() else []


@pytest.fixture(autouse=True)
def untouched():
    before = _state()
    yield
    assert _state() == before, "боевые файлы или каталог AC изменены тестом"


def dump(c, k):
    Path(c).write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tp, n=877, nw=3459, orr=OR_OK, tune=TUNE, freeze=FREEZE, syn=SYN_OK, head=HEAD):
    """База N — `S.TA.registered` / `S.AL.registered` (877 / 3459, максимум; S.AM меньше). None вместо ключа — ключ отсутствует."""
    tp.mkdir(parents=True, exist_ok=True)
    t, c, s, d = tp / "ALL_TRIALS.csv", tp / "CHECKPOINT.json", tp / "SPEC.md", tp / "AC"
    t.write_text(head, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = {"S.AM.registered": dict(n=873, n_wide=3451), "S.AL.registered": dict(n=n, n_wide=nw), "S.TA.registered": dict(n=n, n_wide=nw), "x": 1}
    for name, v in ((G.OR, orr), (G.TUNE, tune), (G.FREEZE, freeze), (G.SYN, syn)):
        if v is not None:
            k[name] = dict(v)
    dump(c, k)
    return t, c, s, d


def call(m, fn, t, c, d, s, **kw):
    return getattr(m, fn)(trials=t, ckpt=c, spec=s, ac_dir=d, **kw)


def reg(tp, m=G, **kw):
    t, c, s, d = setup(tp, **kw)
    call(m, "register", t, c, d, s, now=NOW)
    return t, c, s, d


def chk(m, t, c, d, s) -> list:
    return call(m, "check", t, c, d, s)


def key(c):
    return json.loads(Path(c).read_text(encoding="utf-8"))[G.KEY]


def refusal_problems(m, tp, case) -> list:
    """Отказ регистрации обязан быть ДО первой записи: реестр, CHECKPOINT и дерево побайтно те же (№ 30, 174; AC-M20)."""
    kw = dict(orr=None) if case == "no_or" else dict(tune=None) if case == "no_tune" else dict(freeze=None) if case == "no_freeze" else dict(syn=None) if case == "no_syn" else {}
    t, c, s, d = setup(tp, **kw)
    if case.startswith("parquet_"):
        d.mkdir()
        (d / case[len("parquet_"):]).write_bytes(b"x")
    elif case == "dup_id":
        t.write_text(t.read_text(encoding="utf-8") + "S-ACO,имя,ф,п,с,10.11.2026 04:21:03\n", encoding="utf-8")
    elif case == "key_exists":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.KEY] = dict(n=1, n_wide=1)
        dump(c, k)
    elif case == "bad_format":
        c.write_text(json.dumps(json.loads(c.read_text(encoding="utf-8"))), encoding="utf-8")
    elif case == "no_base":
        dump(c, {G.OR: dict(OR_OK), G.TUNE: dict(TUNE), G.FREEZE: dict(FREEZE), G.SYN: dict(SYN_OK), "x": 1})
    elif case == "syn_not_bool":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.SYN]["admitted"] = "yes"
        dump(c, k)
    elif case == "n1_not_ok":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.TUNE]["n1_ok"] = False
        dump(c, k)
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
    spec = importlib.util.spec_from_file_location("ac_mut_%d" % next(_N), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cli(args, t, c, d):
    env = dict(os.environ, AC_TRIALS=str(t), AC_CKPT=str(c), AC_DIR=str(d))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ac_reg", *args], cwd=str(G.ROOT), env=env, capture_output=True, text=True)

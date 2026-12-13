"""S-TA-REG, тестировщик: общие помощники (тестов здесь нет). Всё через tmp_path: боевые ALL_TRIALS.csv, CHECKPOINT.json, rck.parquet и data/regen/harj_struct/TA/ не пишутся
(фикстура `untouched` сверяет sha боевых файлов и состав каталога TA до и после каждого теста). Мутанты — копии исходника модуля с одной правкой в tmp_path (`mutant`).
API по `S_TA_SPEC.md` разд. 9–10 и образцу `am_reg`: ROWS, IDS, ROWS_NO, NOT_RUN, KEY, SYN, ADD, ADD_WIDE, OUTS, TA_DIR, SPEC, TRIALS, CKPT, admitted, base_n, register, require, check."""
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models_v2.s18 import ta_reg as G

IDS = ("S-TA", "S-TAC", "S-TAX", "S-TAP")
HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "14.11.2026 12:30:00"
SYN_OK = dict(a=True, b=True, c=True, admitted=True, written_at="14.11.2026 12:00:00")
SYN_NO = dict(a=False, b=True, c=True, admitted=False, written_at="14.11.2026 12:00:00")
BOEVOE = (G.TRIALS, G.CKPT)
_N = itertools.count()


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(root) -> dict:
    return {str(p): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _state():
    return [sha(p) for p in BOEVOE if p.exists()], sorted(p.name for p in G.TA_DIR.glob("*")) if G.TA_DIR.is_dir() else []


@pytest.fixture(autouse=True)
def untouched():
    before = _state()
    yield
    assert _state() == before, "боевые файлы или каталог TA изменены тестом"


def dump(c, k):
    Path(c).write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tp, n=873, nw=3451, syn=SYN_OK, head=HEAD):
    tp.mkdir(parents=True, exist_ok=True)
    t, c, s, d = tp / "ALL_TRIALS.csv", tp / "CHECKPOINT.json", tp / "SPEC.md", tp / "TA"
    t.write_text(head, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = {"S.AM.registered": dict(n=n, n_wide=nw), "S.A.registered": dict(n=831, n_wide=3367), "x": 1}
    if syn is not None:
        k["S.TA.SYN"] = dict(syn)
    dump(c, k)
    return t, c, s, d


def reg(tp, m=G, **kw):
    t, c, s, d = setup(tp, **kw)
    m.register(now=NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
    return t, c, s, d


def key(c):
    return json.loads(Path(c).read_text(encoding="utf-8"))[G.KEY]


def refusal_problems(m, tp, case) -> list:
    """Отказ регистрации обязан быть ДО первой записи: реестр, CHECKPOINT и дерево побайтно те же (№ 30, 174)."""
    t, c, s, d = setup(tp, syn=None if case == "no_syn" else SYN_OK)
    if case.startswith("parquet_"):
        d.mkdir()
        (d / case[len("parquet_"):]).write_bytes(b"x")
    elif case == "dup_id":
        t.write_text(t.read_text(encoding="utf-8") + "S-TAX,имя,ф,п,с,10.11.2026 04:21:03\n", encoding="utf-8")
    elif case == "key_exists":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.KEY] = dict(n=1, n_wide=1)
        dump(c, k)
    elif case == "bad_format":
        c.write_text(json.dumps(json.loads(c.read_text(encoding="utf-8"))), encoding="utf-8")
    elif case == "no_base":
        dump(c, {"S.TA.SYN": dict(SYN_OK), "x": 1})
    before = snap(tp)
    try:
        m.register(now=NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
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
    spec = importlib.util.spec_from_file_location("ta_mut_%d" % next(_N), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cli(args, t, c, d):
    env = dict(os.environ, TA_TRIALS=str(t), TA_CKPT=str(c), TA_DIR=str(d))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ta_reg", *args], cwd=str(G.ROOT), env=env, capture_output=True, text=True)

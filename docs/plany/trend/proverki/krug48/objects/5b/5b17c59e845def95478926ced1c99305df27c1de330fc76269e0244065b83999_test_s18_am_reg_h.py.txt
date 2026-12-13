"""S-AM-REG/RUN, тестировщик: общие помощники (тестов здесь нет). Всё через tmp_path: боевые ALL_TRIALS.csv, CHECKPOINT.json, rck.parquet и data/regen/harj_struct/AM/ не пишутся
(фикстура `untouched` сверяет sha боевых файлов и состав каталога AM до и после каждого теста). Мутанты — копии исходника модуля с одной подмешанной правкой в tmp_path (`mutant`)."""
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import am_reg as G
from models_v2.s18 import am_run as RUN

IDS = ("S-AM", "S-AMT", "S-AMX", "S-AMP")
HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "13.11.2026 03:30:00"
SYN_OK = dict(a=True, v=True, admitted=True, written_at="13.11.2026 03:00:00")
SYN_NO = dict(a=False, v=True, admitted=False, written_at="13.11.2026 03:00:00")
SYN_OLD = dict(a=True, v=True, admitted=True, written_at="01.01.2026 00:00:00")
ORIG_CHECK, ORIG_REQUIRE = G.check, G.require
BOEVOE = (G.TRIALS, G.CKPT, RUN.RCK)
_N = itertools.count()


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(root) -> dict:
    return {str(p): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _state():
    return [sha(p) for p in BOEVOE if p.exists()], sorted(p.name for p in G.AM_DIR.glob("*")) if G.AM_DIR.is_dir() else []


@pytest.fixture(autouse=True)
def untouched():
    before = _state()
    yield
    assert _state() == before, "боевые файлы или каталог AM изменены тестом"


def dump(c, k):
    Path(c).write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tp, n=873, nw=3451, syn=SYN_OK, head=HEAD):
    tp.mkdir(parents=True, exist_ok=True)
    t, c, s, d = tp / "ALL_TRIALS.csv", tp / "CHECKPOINT.json", tp / "SPEC.md", tp / "AM"
    t.write_text(head, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = {"S.IV.registered": dict(n=n, n_wide=nw), "S.A.registered": dict(n=831, n_wide=3367), "x": 1}
    if syn is not None:
        k["S.AM.SYN"] = dict(syn)
    dump(c, k)
    return t, c, s, d


def reg(tp, m=G, **kw):
    t, c, s, d = setup(tp, **kw)
    m.register(now=NOW, trials=t, am_dir=d, ckpt=c, spec=s)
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
        t.write_text(t.read_text(encoding="utf-8") + "S-AMX,имя,ф,п,с,10.11.2026 04:21:03\n", encoding="utf-8")
    elif case == "key_exists":
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.KEY] = dict(n=1, n_wide=1)
        dump(c, k)
    elif case == "bad_format":
        c.write_text(json.dumps(json.loads(c.read_text(encoding="utf-8"))), encoding="utf-8")
    elif case == "no_base":
        dump(c, {"S.AM.SYN": dict(SYN_OK), "x": 1})
    before = snap(tp)
    try:
        m.register(now=NOW, trials=t, am_dir=d, ckpt=c, spec=s)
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
    spec = importlib.util.spec_from_file_location("am_mut_%d" % next(_N), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cli(args, t, c, d):
    env = dict(os.environ, AM_TRIALS=str(t), AM_CKPT=str(c), AM_DIR=str(d))
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.am_reg", *args], cwd=str(G.ROOT), env=env, capture_output=True, text=True)


def make_rck(n=24, on=8) -> pd.DataFrame:
    r = np.random.default_rng(5)
    d = pd.bdate_range("2020-01-01", periods=n)
    i = np.arange(n)
    act = i >= on
    months = np.where(act, np.where(i < 16, "2020-02-01", "2020-03-01"), "NaT")
    return pd.DataFrame(dict(d=d, t_plus=d + pd.offsets.BDay(1), rv=np.exp(r.normal(size=n)), lam=np.where(act, 0.01 * (1 + i % 3), 0.0), w_a=r.uniform(size=n), w_b=r.uniform(size=n),
                             F=np.exp(r.normal(size=n)), C=np.exp(r.normal(size=n)), pi=r.uniform(0.1, 0.9, n), active=act, refit_R=pd.to_datetime(months)))


def frames(rck) -> dict:
    out = {}
    for k, f in (("AMT", 1.0), ("AM", 1.01), ("AMX", 1.02), ("AMP", 1.03)):
        df = rck.copy()
        df.loc[df["active"], "F"] *= f
        df["th_c0"] = 0.1 * (f > 1.0)
        out[k] = df
    return out


def rig(tp, mp, mod=RUN, syn=SYN_OK, registered=True):
    """Тестовый стенд прогона: реестр, CHECKPOINT, rck и каталог выходов — копии в tp; run_one подменён (RV t⁺ не читается)."""
    t, c, s, d = setup(tp, syn=syn)
    if registered:
        G.register(now=NOW, trials=t, am_dir=d, ckpt=c, spec=s)
    rck, p = make_rck(), tp / "R" / "rck.parquet"
    p.parent.mkdir()
    rck.to_parquet(p, index=False)
    mp.setattr(G, "CKPT", c)
    mp.setattr(G, "check", lambda: ORIG_CHECK(t, d, c, s))
    mp.setattr(G, "require", lambda i: ORIG_REQUIRE(i, t))
    for k, v in dict(RCK=p, RCK_SHA16=sha(p)[:16], OUT=d).items():
        mp.setattr(mod, k, v)
    r = dict(t=t, c=c, s=s, d=d, p=p, rck=pd.read_parquet(p), calls=[])
    fr = frames(r["rck"])
    mp.setattr(mod, "run_one", lambda kind: r["calls"].append(kind) or fr[kind].copy())
    r["frames"] = fr
    return r

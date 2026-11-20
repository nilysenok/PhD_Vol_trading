"""Тестировщик E5T (Ж-301/302): общие помощники для `tests/test_dre2_*.py`. Тестов здесь нет. Сети нет, боевые `data/dre_fwd`, `data/fwd2` (цены) не читаются и не пишутся.

- `mutant(модуль, правки, тег)` — копия модуля `models_v2/s19/<модуль>.py` с заменами (якорь обязан встречаться ровно один раз) в `DRE2_MUT_DIR` (scratchpad) или в tmp; грузится как
  `<модуль>__<тег>`; `assert_caught(check, mod, ...)` — проверка обязана проходить на боевом модуле и падать на копии.
- `make_fwd2` — синтетический `data/fwd2` (файлы `_main` и манифест E1 с цепочкой `prev`) во временном каталоге; `paths2` — `Paths2` на него.
- `guard` — autouse-фикстура: после теста `r_loss.W5G` прежний (№ 43/52), боевые `data/dre_fwd`, `FREEZE_r3.json`, замок r3 не тронуты (снимок, № 204 г).
"""
import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODDIR = ROOT / "models_v2/s19"
DRE = ROOT / "docs/otchety/harj_struct/DRE"
SLOW = pytest.mark.skipif(not os.environ.get("DRE2_SLOW"), reason="медленный: DRE2_SLOW=1")
EMPTY = hashlib.sha256(b"").hexdigest()
DAYS = ["2026-11-11", "2026-11-12", "2026-11-13", "2026-11-14", "2026-11-16"]  # 14-е — суббота (сессия выходного дня)

from models_v2.s19 import dre2_io as IO  # noqa: E402
from models_v2.s19 import dre2_src as S  # noqa: E402


def refuses(exc, fn, *a, **k):
    """Вызов обязан поднять exc (иначе AssertionError — чтобы `assert_caught` ловил и «не отказал»)."""
    try:
        fn(*a, **k)
    except exc:
        return
    except Exception as e:  # другой сбой — не тот отказ, который проверяется
        raise AssertionError("ожидался отказ %s, получено %r" % (getattr(exc, "__name__", exc), e)) from None
    raise AssertionError("ожидался отказ %s" % getattr(exc, "__name__", exc))


@contextlib.contextmanager
def mutant(modname: str, edits, tag: str):
    src = (MODDIR / (modname + ".py")).read_text(encoding="utf-8")
    for old, new in edits:
        assert src.count(old) == 1, "якорь мутанта %s/%s не уникален или устарел: %r (счёт %d)" % (modname, tag, old[:60], src.count(old))
        src = src.replace(old, new)
    d = Path(os.environ.get("DRE2_MUT_DIR") or tempfile.mkdtemp(prefix="dre2mut_"))
    d.mkdir(parents=True, exist_ok=True)
    name = "%s__%s" % (modname, tag)
    p = d / (name + ".py")
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
        yield m
    finally:
        sys.modules.pop(name, None)


def assert_caught(check, modname: str, edits, tag: str, *a, **k):
    """check(mod, ...) проходит на боевом модуле и падает (AssertionError / отказ) на мутанте."""
    real = sys.modules["models_v2.s19." + modname] if "models_v2.s19." + modname in sys.modules else importlib.import_module("models_v2.s19." + modname)
    check(real, *a, **k)
    with mutant(modname, edits, tag) as m:
        try:
            check(m, *a, **k)
        except (AssertionError, SystemExit):
            return
    raise AssertionError("мутант %s/%s не пойман" % (modname, tag))


def day_bars(day: str, seed: int, last: str = "18:50") -> pd.DataFrame:
    ts = pd.date_range(f"{day} 10:00", f"{day} {last}", freq="10min")
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(ts))))
    return pd.DataFrame({"begin": ts.astype("datetime64[ms]"), "open": c, "high": c * 1.001, "low": c * 0.999, "close": c * 1.0002,
                         "volume": rng.integers(1, 1000, len(ts)).astype("int64"), "value": c * 10.0})


def manifest_append(out: Path, row: dict) -> None:
    """Формат E1 (`fwd2_m10_io.manifest_append`): prev = sha256 всех прежних байт, ключи отсортированы."""
    mf = out / "manifest.jsonl"
    raw = mf.read_bytes() if mf.exists() else b""
    row = {**row, "prev": IO.sha_bytes(raw) if raw else EMPTY}
    with open(mf, "ab") as f:
        f.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def day_file(root: Path, inst: str, day: str) -> Path:
    return root / "fwd2" / inst / f"{inst}_{day}_main.parquet"


def make_fwd2(root: Path, days=DAYS, insts=S.INSTRUMENTS, skip=()) -> Path:
    out = root / "fwd2"
    for i, d in enumerate(days):
        for k, inst in enumerate(insts):
            if (inst, d) in skip:
                continue
            df = day_bars(d, 1000 * i + k)
            p = day_file(root, inst, d)
            p.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(p, index=False)
            manifest_append(out, dict(secid=inst, day=d, kind="main", sha256=IO.sha_file(p), rows=len(df), first_begin=str(df.begin.min()), last_begin=str(df.begin.max()),
                                      loaded_at="2026-11-20T19:00:00", pages=1, delay_min=15, loader_sha256="x"))
    return out


def resync_manifest(root: Path) -> None:
    """После правки файлов: манифест пересобирается (sha = новые байты, цепочка валидна) — «манифест пересинхронизирован»."""
    out = root / "fwd2"
    mf = out / "manifest.jsonl"
    rows = [json.loads(x) for x in mf.read_text(encoding="utf-8").splitlines()]
    mf.unlink()
    for r in rows:
        manifest_append(out, {**{k: v for k, v in r.items() if k != "prev"}, "sha256": IO.sha_file(day_file(root, r["secid"], r["day"]))})


def paths2(root: Path, lock: bool = False) -> S.Paths2:
    lk = root / "OPENED_DRE_r3.json"
    if lock:
        lk.write_text("{}")
    return S.Paths2(fwd2=root / "fwd2", manifest=root / "fwd2/manifest.jsonl", lock=lk)


@pytest.fixture(scope="session")
def fwd2_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("fwd2_tpl")
    make_fwd2(root)
    return root


@pytest.fixture
def fwd2(fwd2_template, tmp_path):
    """Свежая копия синтетического fwd2 (файлы можно портить)."""
    shutil.copytree(fwd2_template / "fwd2", tmp_path / "fwd2")
    return tmp_path


def _snap_live() -> dict:
    ps = [ROOT / "data/dre_fwd", DRE / "FREEZE_r3.json", ROOT / "data/dre_fwd/OPENED_DRE_r3.json"]
    return IO.snapshot(ps)


@pytest.fixture(autouse=True)
def guard():
    """№ 43/52: подмена `r_loss.W5G` не утекает из теста; № 204 г: боевые `data/dre_fwd`, FREEZE_r3, замок r3 тест не трогает; мутант не остаётся в sys.modules."""
    from models_v2.s18 import r_loss as RL
    w5, snap = RL.W5G, _snap_live()
    yield
    assert RL.W5G == w5, "тест оставил r_loss.W5G подменённым (№ 43/52)"
    assert _snap_live() == snap, "тест изменил боевые data/dre_fwd / FREEZE_r3 / замок r3 (№ 204 г)"
    assert not [k for k in sys.modules if "__" in k and k.startswith("dre2_")], "мутант остался в sys.modules"

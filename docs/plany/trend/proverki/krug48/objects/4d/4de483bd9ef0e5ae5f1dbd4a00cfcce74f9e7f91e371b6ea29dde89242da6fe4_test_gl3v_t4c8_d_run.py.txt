"""K8-4 (Р6-ARH8, автор кодера): счёт dev цикла 8 — сторож регистрации, запись ряда, `--check`, CLI. Синтетический кадр (3 бумаги), реестр и каталог — в tmp_path; боевой реестр не пишется."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import ladder as LD, run as RUN, run_calc as RC, run_io as IO

SHA = ("c" * 64, "p" * 64)


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            path = k.get("path", a[pos] if len(a) > pos else reestr.REESTR)
            if Path(path).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


def make_ctx(h: int = 1, seed: int = 7, nt: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", "2021-12-30")
    n, tk = len(d), [f"T{i:02d}" for i in range(nt)]
    key = pd.DataFrame({"date": np.repeat(d, nt), "ticker": tk * n})
    key["tp"] = np.repeat(d.shift(1), nt)
    lat = np.repeat(np.cumsum(rng.normal(0, 0.05, n)) * 0.2 - 8.0, nt) + np.tile(np.linspace(-0.2, 0.2, nt), n)
    key["y"] = np.exp(lat + rng.normal(0, 0.4, nt * n))
    z = lambda s: lat + rng.normal(0, s, nt * n)  # noqa: E731
    col = {"lb0": z(0.30), "lf0": z(0.45), "llin": z(0.32), "lgbm": z(0.32), "ll": z(0.35), "lx": z(0.40)}
    return RUN.ctx_of(h, key, {k: v for k, v in col.items() if k in {1: ("lb0", "lf0", "llin", "lgbm"), 5: ("lb0", "lf0", "ll"), 22: ("lb0", "lf0", "ll", "lx")}[h]}, z(0.3))


def register_all(path: Path, h: int, sha=SHA) -> None:
    for i in LD.registered(h):
        reestr.register(i, "T4", "C8", "dev", sha[0], sha[1], "t", path, h=h)


def snapshot(*paths: Path) -> dict:
    out = {}
    for p in paths:
        for f in sorted(Path(p).rglob("*")) if Path(p).is_dir() else [Path(p)]:
            if f.is_file():
                out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Один счёт h1 на синтетике (без перестановок — к2 проверяет test_gl3v_t4c8_d_perm)."""
    root = tmp_path_factory.mktemp("k8d")
    reg, out = root / "r.csv", root / "out"
    out.mkdir()
    register_all(reg, 1)
    ctx = make_ctx()
    u = RC.compute(ctx, strict=False, with_c2=False, log=lambda *_: None)
    return dict(reg=reg, out=out, ctx=ctx, u=u)


def test_refuses_without_registration_and_writes_nothing(tmp_path, monkeypatch):
    reg, out = tmp_path / "r.csv", tmp_path / "out"
    out.mkdir()
    reestr.register("T4C8H1.HH", "T4", "C8", "dev", *SHA, "", reg, h=1)           # зарегистрирована одна пара из 14
    monkeypatch.setattr(RC, "compute", lambda *a, **k: pytest.fail("счёт запущен без регистрации"))
    before = snapshot(reg, out)
    with pytest.raises(RUN.NotRegistered, match="не зарегистрировано"):
        RUN.run_h(1, reg, out, ctx=make_ctx(), strict=False, sha=SHA, pin=False)
    assert snapshot(reg, out) == before and not list(out.iterdir())


@pytest.mark.parametrize("bad", [("x" * 64, SHA[1]), (SHA[0], "x" * 64)])
def test_refuses_when_sha_differs_from_registration(tmp_path, monkeypatch, bad):
    reg, out = tmp_path / "r.csv", tmp_path / "out"
    out.mkdir()
    register_all(reg, 1)
    monkeypatch.setattr(RC, "compute", lambda *a, **k: pytest.fail("счёт запущен при расхождении sha"))
    before = snapshot(reg, out)
    with pytest.raises(RUN.NotRegistered, match="sha"):
        RUN.run_h(1, reg, out, ctx=make_ctx(), strict=False, sha=bad, pin=False)
    assert snapshot(reg, out) == before


def test_refuses_unknown_h_and_empty_registry(tmp_path):
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(2, tmp_path / "r.csv", SHA, tmp_path, pin=False)
    with pytest.raises(RUN.NotRegistered, match="не зарегистрировано"):
        RUN.guard(5, tmp_path / "none.csv", SHA, tmp_path, pin=False)
    assert not (tmp_path / "none.csv").exists()


def test_synthetic_run_writes_unit_results_and_refuses_repeat(done, monkeypatch):
    reg, out, u = done["reg"], done["out"], done["u"]
    monkeypatch.setattr(RC, "compute", lambda *a, **k: u)                             # счёт уже сделан фикстурой
    logs = []
    RUN.run_h(1, reg, out, ctx=done["ctx"], strict=False, sha=SHA, pin=False, log=logs.append)
    p = IO.unit_path(1, out)
    assert p.exists() and p.name == "T4C8H1.unit_h1_O.pkl"
    res = {r["id"] for r in reestr.read(reg) if r["kind"] == "res"}
    assert {LD.pid(1, i) for i in ("B0", "HH", "F", "C1k", "HHg", "HH.2018")} <= res and LD.pid(1, "G") not in res
    before = snapshot(reg, out)
    with pytest.raises(RUN.NotRegistered, match="уже"):
        RUN.run_h(1, reg, out, ctx=done["ctx"], strict=False, sha=SHA, pin=False)
    assert snapshot(reg, out) == before


def test_rfit_snapshots_are_in_the_series_by_month(done):
    rf = done["u"]["rfit"]["HH"]
    assert len(rf) == len(IO.pd.to_datetime(rf["D"]).dt.to_period("M").unique()) and {"D", "point", "params", "level_dev"} <= set(rf.columns)
    assert set(done["u"]["rfit"]) >= {"HH", "HHk", "HHp", "HHg", "HH.2018"}


def test_second_write_with_other_content_refused_same_content_ok(done, tmp_path):
    p = tmp_path / "T4C8H1.unit_h1_O.pkl"
    u = done["u"]
    assert IO.write_unit(p, u) == "записан"
    raw = p.read_bytes()
    assert "то же" in IO.write_unit(p, u)
    u2 = dict(u, series={**u["series"], "F": np.nextafter(u["series"]["F"], 9.0)})
    with pytest.raises(FileExistsError, match="иным содержимым"):
        IO.write_unit(p, u2)
    assert p.read_bytes() == raw


def test_check_writes_nothing_and_passes_on_honest_run(done, capsys):
    reg, out = done["reg"], done["out"]
    before, mt = snapshot(reg, out), {f: f.stat().st_mtime_ns for f in Path(out).iterdir()}
    assert RUN.check((1, 5), reg, out, log=print) == 0
    assert snapshot(reg, out) == before and {f: f.stat().st_mtime_ns for f in Path(out).iterdir()} == mt
    assert "h1: ок" in capsys.readouterr().out and not list(Path(out).glob("*.tmp*"))


@pytest.mark.parametrize("what", ["pool", "ser_f", "snap", "reg"])
def test_check_catches_substitution(done, tmp_path, what):
    u = pickle.loads(pickle.dumps(done["u"]))
    reg = done["reg"]
    if what == "pool":
        u["series"]["HH½"] = np.nextafter(u["series"]["HH½"], 9.0)
    elif what == "ser_f":
        u["series"]["F"] = u["series"]["F"] + 1e-9
    elif what == "snap":                                                              # месяц без точки: ряд сдвинут от ядра
        rf = u["rfit"]["HH"]
        m = int(np.flatnonzero(~rf["active"].to_numpy())[0])
        d = u["key"]["date"].to_numpy("datetime64[ns]")
        a = pd.to_datetime(rf["D"]).to_numpy("datetime64[ns]")
        u["series"]["HH"] = u["series"]["HH"].copy()
        u["series"]["HH"][(d >= a[m]) & (d < a[m + 1])] += 1e-6
    else:
        reg = tmp_path / "r.csv"
        register_all(reg, 1)                                                          # реестр без результатов
    bad = IO.check_unit(u, 1) + IO.check_registry(u, 1, reg)
    assert bad, "подмена не поймана"


def test_cli_unknown_arguments_refuse_without_side_effects(tmp_path):
    before = snapshot(reestr.REESTR)
    for a in (["--help"], ["--h"], ["--h", "2"], ["--h", "1", "--x"], ["--dry-run", "--check"], [], ["1"]):
        with pytest.raises(SystemExit):
            RUN.parse(a)
    assert RUN.parse(["--h", "5"]) == ("run", 5) and RUN.parse(["--check"]) == ("--check", None) and RUN.parse(["--dry-run", "--h", "22"]) == ("--dry-run", 22)
    assert snapshot(reestr.REESTR) == before


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
HEAVY = {"numpy", "pandas", "torch", "models_v2"}  # первый импорт любой из этих библиотек читает переменные потоков: установка — строго раньше


def threads_set_by(src: str, monkeypatch) -> tuple:
    """Что задаёт сам лист (Р7-T8, классы № 43/52): исполняет в изолированном словаре только начало исходника `run.py` до первого импорта numpy / pandas / torch / models_v2
    при подменённом `os.environ` (все переменные потоков заранее «1», как после импорта `m7z/nn3_fit.py`). Окружение процесса pytest не читается и не меняется.
    Возвращает (NUM_THREADS листа, значения переменных после установки, число операторов до первого тяжёлого импорта)."""
    import ast
    import os

    head = []
    for n in ast.parse(src).body:
        mods = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [(n.module or "").split(".")[0]] if isinstance(n, ast.ImportFrom) else []
        if HEAVY & set(mods):
            break
        head.append(n)
    env = dict.fromkeys(THREAD_VARS, "1")
    monkeypatch.setattr(os, "environ", env)
    ns = {"__name__": "t4c8_run_head_probe"}
    exec(compile(ast.Module(body=head, type_ignores=[]), "run_head", "exec"), ns)
    return ns.get("NUM_THREADS"), {k: env[k] for k in THREAD_VARS}, len(head)


def test_num_threads_is_two_and_files_not_longer_than_300_lines(monkeypatch):
    """Число потоков — то, что задаёт лист t4c8 (`NUM_THREADS` и установка переменных до импорта numpy), а не окружение процесса: другие модули (`m7z/nn3_fit.py`, `m7/run.py`)
    при импорте ставят `OMP_NUM_THREADS=1`, и проверка `os.environ` падала в общем прогоне в зависимости от порядка импорта."""
    n, env, k = threads_set_by(Path(RUN.__file__).read_text(encoding="utf-8"), monkeypatch)
    assert RUN.NUM_THREADS == 2 and n == 2 and k >= 3
    assert env == dict.fromkeys(THREAD_VARS, "2"), env
    for f in Path(RUN.__file__).parent.glob("run*.py"):
        assert len(f.read_text().splitlines()) <= 300, f.name


@pytest.mark.parametrize("old,new", [
    ("NUM_THREADS = 2", "NUM_THREADS = 1"),                                       # лист задаёт 1 поток
    ("    os.environ[_v] = str(NUM_THREADS)", "    pass"),                           # цикл установки ничего не ставит
    ("    os.environ[_v] = str(NUM_THREADS)", "    os.environ[_v] = '1'"),            # переменные — 1, константа — 2
    ('"OMP_NUM_THREADS", ', ""),                                                    # OpenMP выпал из списка
    ("import os\n\nNUM_THREADS", "import os\nimport numpy as _np\n\nNUM_THREADS"),   # установка после импорта numpy — поздно
])
def test_mutant_t4c8_does_not_set_two_threads_is_caught(old, new, monkeypatch):
    src = Path(RUN.__file__).read_text(encoding="utf-8")
    assert old in src, old
    n, env, _ = threads_set_by(src.replace(old, new, 1), monkeypatch)
    assert not (n == 2 and env == dict.fromkeys(THREAD_VARS, "2")), "мутант не пойман"


def test_thread_check_ignores_process_environment(monkeypatch):
    """Окружение процесса «1» (после импорта nn3_fit) честную проверку не ломает."""
    import os
    monkeypatch.setitem(os.environ, "OMP_NUM_THREADS", "1")
    n, env, _ = threads_set_by(Path(RUN.__file__).read_text(encoding="utf-8"), monkeypatch)
    assert n == 2 and env["OMP_NUM_THREADS"] == "2"

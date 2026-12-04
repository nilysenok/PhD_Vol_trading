"""HARJ-K5, порядок: регистрация 36 пар до счёта (реестр во временном файле, боевой не трогается), расчёт до регистрации отказывает, DEV.csv записан раньше первого full, full до DEV.csv отказывает,
отказ без записи, неизвестный флаг. Сети и реальных данных нет; «круг 4» в тестах — синтетические таблицы прежних клеток во временном каталоге (`write_prior`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S3
from models_v2.gl3v.harj_k4 import k4_spec as S4
from models_v2.gl3v.harj_k5 import k5_komanda as R, k5_kontrol as KC, k5_reg as reg, k5_spec as S
from tests.test_gl3v_harj_k3_kit import killed, load_mutant, prep, raw_panel

RAW = raw_panel(seed=7, defect=("IRAO", "2015-01-20"))
KOM = "models_v2.gl3v.harj_k5.k5_komanda"
FAR = 900.0  # синтетические числа прежних клеток: далеко вне коридора и хуже любой клетки круга 5


def write_prior(docs4, out4) -> None:
    """Таблицы круга 4, какими их читает круг 5: DEV.csv, FULL.csv (16 клеток × 3 горизонта), STUPENI.csv (28 строк прежних клеток и круга 3). Все числа — FAR (не в коридоре)."""
    docs4.mkdir(parents=True, exist_ok=True)
    out4.mkdir(parents=True, exist_ok=True)
    ids = [s.id for s in S.PRIOR]
    dev = pd.DataFrame([{"id": i, "h": h, "adm": True, "error": "", "m17_dev": FAR} for i in ids for h in S.HORIZONS])
    full = pd.DataFrame([{"id": i, "h": h, "adm": True, "error": "", "m17_full": FAR} for i in ids for h in S.HORIZONS])
    st = pd.DataFrame([{"id": s.id, "источник": "круг 4" if s.id.startswith("K4.") else "круг 3", "n_train_min": 330, "замен_фильтром": 0,
                        **{f"h{h}_{k}": FAR for h in S.HORIZONS for k in ("М17_dev", "М17_full", "среднее_9_годовых")}} for s in [*S.PRIOR, *S.K3_OTHER]])
    for name, df in (("DEV.csv", dev), ("FULL.csv", full), ("STUPENI.csv", st)):
        (docs4 / name).write_text("# синтетика\n" + df.to_csv(index=False), encoding="utf-8")


def write_k4_refs(p_by_scope: dict) -> None:
    """Готовые ряды окна 4 года круга 4 (четыре клетки): на синтетике — те же движком, чтобы контроль воспроизведения было с чем сверять."""
    for scope, p in p_by_scope.items():
        for nj, nov, rid in KC.CELLS:
            for h in S.HORIZONS:
                fr, _ = D.forecast(p, S.build_cell(nj, 4, nov), h, scope)
                fr.to_parquet(S4.series_path(S4.BY_ID[rid], h, scope), index=False)


def setup_env(monkeypatch, tmp_path):
    monkeypatch.setattr(S3, "inputs_sha", lambda: "i" * 64)
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out5")
    monkeypatch.setattr(S, "DOCS", tmp_path / "docs5")
    monkeypatch.setattr(S4, "OUT", tmp_path / "out4")
    monkeypatch.setattr(S4, "DOCS", tmp_path / "docs4")
    monkeypatch.setattr(D, "load_panel", lambda scope, fill=None: prep(RAW, scope))
    write_prior(tmp_path / "docs4", tmp_path / "out4")
    return tmp_path


def pipeline_run(tmp_path_factory, name: str, real_control: bool):
    """Генератор для module-фикстур: весь порядок (регистрация → скан → dev → full → выходы) на синтетике во временных каталогах; real_control=False — контроль воспроизведения подменён «ok» (быстро)."""
    mp = pytest.MonkeyPatch()
    root = setup_env(mp, tmp_path_factory.mktemp(name))
    if real_control:
        write_k4_refs({w: prep(RAW, w) for w in ("dev", "full")})
    else:
        mp.setattr(KC, "run", lambda window: {f"h1.{window}": {"K4.stub": {"ok": True, "max_rel_f": 0.0}}})
    for cmd in (R.cmd_register, R.cmd_scan, R.cmd_dev, R.cmd_full, R.cmd_out):
        cmd()
    yield root
    mp.undo()


@pytest.fixture
def env(tmp_path, monkeypatch):
    return setup_env(monkeypatch, tmp_path)


def snapshot(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def must_exit(fn, text: str) -> None:
    """Отказ именно по существу: SystemExit с названным текстом; иначе — AssertionError (не отказал или отказал по другой причине)."""
    try:
        fn()
    except SystemExit as e:
        assert text in str(e), f"отказ по другой причине: {e}"
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"другой отказ {e!r}")
    raise AssertionError("не отказал")


def check_before_register(mod_run) -> None:
    must_exit(lambda: mod_run.compute(S.NEW[0], 1, "dev", prep(RAW, "dev")), "не зарегистрированы")
    assert not S.OUT.exists() or not list(S.OUT.glob("*.parquet"))


def check_full_before_dev(mod_run) -> None:
    must_exit(mod_run.cmd_full, "до записи таблицы dev")


def test_no_calculation_before_registration(env):
    check_before_register(R)
    assert not reg.rows()
    for cmd in (R.cmd_dev, R.cmd_scan, R.cmd_full):
        with pytest.raises(SystemExit):
            cmd()
    assert not any(p.suffix == ".parquet" for p in env.rglob("*"))


def test_register_36_pairs_once(env):
    ids = R.cmd_register()
    assert len(ids) == 36 and len(reg.rows()) == 36 and len({(r["id"], r["h"]) for r in reg.rows()}) == 36
    assert {r["scope"] for r in reg.rows()} == {"dev"} and all(r["cycle"] == "K5" and r["team"] == "HARJ" and r["id"].startswith("K5.") for r in reg.rows())
    assert all(f"карточка {S.card_sha()[:16]}" in r["note"] and r["code_sha"] == S.code_sha() for r in reg.rows())
    before = snapshot(env)
    with pytest.raises(SystemExit):
        R.cmd_register()
    assert snapshot(env) == before  # отказ — без записи


def test_calculation_refused_after_card_or_code_change(env, monkeypatch):
    R.cmd_register()
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    must_exit(lambda: reg.need_registered(), "sha счётного кода изменился")
    monkeypatch.undo()
    setup_env(monkeypatch, env)  # undo снял и подмены окружения: возвращаем их, реестр тот же
    monkeypatch.setattr(S, "card_sha", lambda: "f" * 64)
    must_exit(lambda: reg.need_registered(), "карточка изменена")


def test_full_needs_written_dev_table(env):
    R.cmd_register()
    check_full_before_dev(R)
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "DEV.csv").write_text("id,h\n", encoding="utf-8")
    must_exit(R.cmd_full, "до записи таблицы dev")  # sha256 не записан
    (S.DOCS / "DEV.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    must_exit(R.cmd_full, "изменён после записи")


def test_order_mutants(env):
    m = load_mutant(KOM, "    reg.need_registered()\n    p = D.load_panel(scope) if panel is None else panel", "    p = D.load_panel(scope) if panel is None else panel", "noreg5")
    assert killed(check_before_register, m)
    m2 = load_mutant(KOM, '        raise SystemExit("full до записи таблицы dev (DEV.csv / DEV.sha256 нет)")', "        return {}", "nodev5")
    reg.register_all()
    assert killed(check_full_before_dev, m2)


def test_unknown_flag_refused_without_write(env):
    before = snapshot(env)
    assert R.main(["--freeze"]) == 2 and R.main([]) == 2 and R.main(["--pary"]) == 2
    assert snapshot(env) == before


def test_prior_synthetic_world_has_all_sixteen_cells(env):
    d = pd.read_csv(S4.DOCS / "DEV.csv", comment="#")
    assert set(d["id"]) == {s.id for s in S.PRIOR} and len(d) == 48 and np.all(d["m17_dev"] == FAR)

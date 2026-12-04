"""HARJ-POD, порядок круга на синтетической панели во временном каталоге (реестр, документы, ряды — свои): карточка (sha) → регистрация → контроль → dev (`DEV.csv` + sha256) → full и тест 2019 → выходы;
расчёт до регистрации и full до `DEV.csv` — отказ; отбор реестра — по множеству пар карточки, не по префиксу; клетки равны `KLETKI.csv`; числа выходов равны пересчёту; `--check` не пишет и ловит порчу.
Мутанты — копия модуля с подложенной правкой — обязаны уронить проверку."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_h1 import metr as M1
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_komanda as K, pd_metr as M, pd_reg as R, pd_shagi as SH, pd_spec as S
from tests.s_harj_pod_kit import killed, load_mutant, panel

N = 6
CARD = ("id,forma,skachki,okna,okno_let,pereocenka,istochnik\nT.new1,0.5,1,per,6,12,\nT.new2,0.25,\"J,lag1\",nep,ras,6,\nT.old,0.5,1,per,6,12,K5\n")
LUCH0 = {"id": "PRIOR", "krug": 5, "full": {"1": 1.92, "5": 2.96, "22": 3.6}, "test": {"1": 1.188, "5": 1.652, "22": 1.824}, "dev": {"1": 0.28, "5": 0.37, "22": 0.51}, "D": 300.0, "R": 1.67}
SCHET0 = {"full": 147, "t2019": 6, "pary_t2019": ["K5.k1-N-W6.T2019.h1"], "krugi": {}}


@pytest.fixture(scope="module")
def pan():
    return panel(0.5, ("jump",))


def make_env(root: Path, pan: pd.DataFrame, mp: pytest.MonkeyPatch, card: str = CARD, registered_old: bool = True) -> list:
    mp.setattr(S, "ROOT", root)
    mp.setattr(S, "DOCS_BASE", root / "docs")
    mp.setattr(S, "OUT_BASE", root / "out")
    mp.setattr(S, "REGISTRY", root / "REESTR.csv")
    mp.setattr(S, "inputs_sha", lambda: "0" * 64)
    mp.setattr(S, "DEV_YEARS", (2017, 2018))
    mp.setattr(S, "FULL_YEARS", (2017, 2018, 2019))
    mp.setitem(M1.YEARS, "dev", (2017, 2018))
    mp.setitem(M1.YEARS, "full", (2017, 2018, 2019))
    mp.setattr(SH, "FIXED", ())
    mp.setattr(SH, "ITOG_T2019", root / "нет_{h}.parquet")
    mp.setattr(SH, "LOAD", lambda scope: pan.copy())
    SH._MEMO.clear()  # noqa: SLF001
    (root / "docs" / f"K{N}").mkdir(parents=True)
    (root / "docs" / f"K{N}" / "KLETKI.csv").write_text(card, encoding="utf-8")
    (root / "docs" / f"K{N}" / "KARTOCHKA.md").write_text("карточка до счёта\n", encoding="utf-8")
    (root / "docs" / "LUCHSHAYA.json").write_text(json.dumps(LUCH0), encoding="utf-8")
    (root / "docs" / "SCHET.json").write_text(json.dumps(SCHET0), encoding="utf-8")
    cells = S.read_cells(N)
    old = next(c for c in cells if c.istochnik)
    for h in S.HORIZONS:
        if registered_old:
            reestr.register(old.id, "HARJ", "K5", "dev", "x" * 64, "y" * 64, "круг-источник", path=root / "REESTR.csv", h=h)
        for scope in ("dev", "full"):
            fr, _ = E.forecast(pan, old, h, scope)
            S.series_path(old, h, scope, N).parent.mkdir(parents=True, exist_ok=True)
            fr.to_parquet(S.series_path(old, h, scope, N), index=False)
    return list(cells)


def snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def test_cells_equal_kletki_csv(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        cells = make_env(tmp_path, pan, mp)
        rows = list(csv.DictReader(CARD.splitlines()))
        assert [c.id for c in cells] == [r["id"] for r in rows]
        assert [(c.lam, c.jcols, c.nov, c.okno_let, c.pereocenka, c.istochnik) for c in cells] == [
            (0.5, ("jump",), False, 6.0, 12, ""), (0.25, ("jump", "jump_lag1"), True, None, 6, ""), (0.5, ("jump",), False, 6.0, 12, "K5")]
        assert S.pairs(cells) == [(c, h) for c in ("T.new1", "T.new2") for h in S.HORIZONS] + [(c + ".T2019", h) for c in ("T.new1", "T.new2", "T.old") for h in S.HORIZONS]


def check_no_calc_before_registration(mod_komanda=SH) -> None:
    try:
        mod_komanda.cmd_dev(N, S.read_cells(N))
    except SystemExit as e:
        assert "не зарегистрированы" in str(e)
        return
    raise AssertionError("расчёт dev до регистрации прошёл")


def check_full_needs_dev_csv(mod_shagi) -> None:
    try:
        mod_shagi.cmd_full(N, S.read_cells(N))
    except SystemExit as e:
        assert "full до записи таблицы dev" in str(e)
        return
    raise AssertionError("full до DEV.csv прошёл")


def registered_env(root, pan, mp):
    cells = make_env(root, pan, mp)
    SH.karta(N)
    R.register_all(N, cells)
    return cells


def test_no_calculation_before_registration(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        make_env(tmp_path, pan, mp)
        (tmp_path / "docs" / f"K{N}" / SH.KONTROL).write_text('{"x": {"ok": true}}', encoding="utf-8")  # контроль не мешает: проверяется именно регистрация
        check_no_calc_before_registration()
        with pytest.raises(SystemExit):
            SH.cmd_test(N, S.read_cells(N))
        assert not (tmp_path / "docs" / f"K{N}" / SH.DEV_CSV).exists()


def test_mutant_calculation_before_registration(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        make_env(tmp_path, pan, mp)
        (tmp_path / "docs" / f"K{N}" / SH.KONTROL).write_text('{"x": {"ok": true}}', encoding="utf-8")
        m = load_mutant("models_v2.gl3v.harj_pod.pd_shagi", "R.need_registered(n, cells)\n    need_control(n)\n    if (S.docs(n) / DEV_CSV).exists():", "need_control(n)\n    if (S.docs(n) / DEV_CSV).exists():", "noreg")
        assert killed(check_no_calc_before_registration, m)


def test_full_and_test2019_only_after_dev_csv(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        cells = registered_env(tmp_path, pan, mp)
        check_full_needs_dev_csv(SH)
        with pytest.raises(SystemExit):
            SH.cmd_test(N, cells)
        assert not (tmp_path / "docs" / f"K{N}" / SH.FULL_CSV).exists() and not (tmp_path / "docs" / f"K{N}" / SH.TEST_CSV).exists()
        m = load_mutant("models_v2.gl3v.harj_pod.pd_shagi", "    dev = dev_gate(n)\n    if (S.docs(n) / FULL_CSV).exists():", "    dev = pd.DataFrame()\n    if (S.docs(n) / FULL_CSV).exists():", "nodev")
        assert killed(check_full_needs_dev_csv, m)


def test_registry_selection_by_pairs_not_prefix(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        cells = make_env(tmp_path, pan, mp)
        for cid in ("T.new1.extra", "T.new10", "T.new2x.T2019"):  # чужие id с тем же префиксом
            reestr.register(cid, "HARJ", "ZZ", "dev", "x" * 64, "y" * 64, "чужая", path=tmp_path / "REESTR.csv", h=5)
        SH.karta(N)
        R.register_all(N, cells)
        want = {"reg": 6 + 9 + 3, "res": 0}  # 2 новые клетки × 3 + 3 клетки × 3 теста + 3 пары готовых рядов
        assert R.counts(cells) == want and not R.check(N, cells)
        assert all(r["id"] not in ("T.new1.extra", "T.new10", "T.new2x.T2019") for r in R.mine(cells))
        m = load_mutant("models_v2.gl3v.harj_pod.pd_reg", 'keys = {(i, str(h)) for i, h in S.pairs(cells)} | {(c.id, str(h)) for c in cells for h in S.HORIZONS}\n    return [r for r in rows() if (r["id"], r.get("h")) in keys]',
                        'return [r for r in rows() if any(r["id"].startswith(c.id) for c in cells)]', "pref")
        assert m.counts(cells) != want, "отбор по префиксу не отличается от отбора по паре: мутант не пойман"


def test_registration_is_all_or_nothing_and_once(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        cells = registered_env(tmp_path, pan, mp)
        before = (tmp_path / "REESTR.csv").read_bytes()
        with pytest.raises(SystemExit):
            R.register_all(N, cells)
        assert (tmp_path / "REESTR.csv").read_bytes() == before
        (tmp_path / "docs" / f"K{N}" / "KARTOCHKA.md").write_text("изменена\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            SH.karta(N)
        with pytest.raises(SystemExit):
            R.need_registered(N, cells)


def best_independent(cells: list) -> str:
    dmin = min(c["D"] for c in cells)
    return min((c for c in cells if c["D"] - dmin < 0.1 - 1e-9), key=lambda c: c["R"])["id"]


def test_full_order_numbers_equal_recompute_and_check_is_read_only(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        cells = make_env(tmp_path, pan, mp)
        assert K.main(["--krug", str(N), "--all"]) == 0
        d = tmp_path / "docs" / f"K{N}"
        for name in ("KARTA.json", "KONTROL.json", "DEV.csv", "DEV.sha256", "FULL.csv", "T2019.csv", "VYBOR.md", "REZULTAT.md", "STUPENI.csv", "GATES.md", "LUCHSHAYA_DO.json", "SCHET_KRUGA.json"):
            assert (d / name).exists(), name
        assert K.main(["--krug", str(N), "--all"]) == 0  # повтор: выполненные шаги пропускаются, ничего не считается заново
        dev, full, test = (pd.read_csv(d / n, comment="#") for n in ("DEV.csv", "FULL.csv", "T2019.csv"))
        stu = pd.read_csv(d / "STUPENI.csv").set_index("id")
        pf, nums = pan, []
        for c in cells:  # независимый пересчёт чисел движком и метриками
            F, T, Dv = {}, {}, {}
            for h in S.HORIZONS:
                fd, ff, ft = E.forecast(pf, c, h, "dev")[0], E.forecast(pf, c, h, "full")[0], E.run_test(pf, c, h)[0]
                Dv[h], F[h], T[h] = M.m17_window(fd, "dev"), M.m17_window(ff, "full"), M.m17_years(ft, [2019])
                assert abs(val(dev, c.id, h, "m17_dev") - Dv[h]) < 1e-12 and abs(val(full, c.id, h, "m17_full") - F[h]) < 1e-12 and abs(val(test, c.id, h, "m17_test2019") - T[h]) < 1e-12
            nums.append({"id": c.id, "D": M.dist(F, T), "R": M.r_value(Dv)})
            assert abs(stu.loc[c.id, "D_%"] - nums[-1]["D"]) < 1e-9 and abs(stu.loc[c.id, "R"] - nums[-1]["R"]) < 1e-12
        best = best_independent(nums)
        first = (d / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith(f"Лучшая клетка: {best}, D = "), first
        sch = json.loads((tmp_path / "docs" / "SCHET.json").read_text())
        assert sch["full"] == 147 + 6 and sch["t2019"] == 6 + 9 and sch["krugi"][str(N)]["t2019_v_kruge"] == 9 and sch["krugi"][str(N)]["full_v_kruge"] == 6
        assert json.loads((tmp_path / "docs" / "LUCHSHAYA.json").read_text())["id"] == best
        assert R.counts(cells)["res"] == 6 + 9, "результат ровно один у каждой посчитанной пары (dev у новых клеток, валидация 2018 у тестов)"
        SH._MEMO.clear()  # noqa: SLF001
        snap = snapshot(tmp_path)
        assert K.check(N) == [] and K.main(["--krug", str(N), "--check"]) == 0
        assert snapshot(tmp_path) == snap, "--check записал файлы"
        # порча: правка таблицы full после записи — пересборка видит
        (d / "FULL.csv").write_text((d / "FULL.csv").read_text(encoding="utf-8").replace(f"{full['m17_full'].iloc[0]}", "0.123456", 1), encoding="utf-8")
        SH._MEMO.clear()  # noqa: SLF001
        assert any("FULL.csv" in b or "STUPENI" in b or "REZULTAT" in b for b in K.check(N))


def val(df, cid, h, col):
    return float(df[(df["id"] == cid) & (df["h"] == h)][col].iloc[0])


def test_unknown_flags_refused_without_writes(tmp_path, pan):
    with pytest.MonkeyPatch.context() as mp:
        make_env(tmp_path, pan, mp)
        snap = snapshot(tmp_path)
        assert K.main(["--freeze"]) == 2 and K.main(["--krug", "6", "--zzz"]) == 2 and K.main(["--krug", "x", "--all"]) == 2
        assert snapshot(tmp_path) == snap

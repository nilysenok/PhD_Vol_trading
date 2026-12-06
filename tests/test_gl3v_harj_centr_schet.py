"""HARJ-CENTR, T8: счётчики. Пара без регистрации не считается (число не вычисляется); повтор записанного числа счётчик не увеличивает; итог = начало (`POD/SCHET.json`: full 330, тест 2019 207 актов, 204 пары) + сумма кругов;
`--check` ловит расхождение `SCHET.json` и реестра. Сквозной прогон на синтетике (4 клетки, 17 бумаг): `--reg` → `--all` → повтор → `--check`; акты теста без новой информации находятся по совпадению рядов (окно 60 и 66 — один ряд теста).
Мутанты: число без регистрации; дубль результата; итог без начала; `--check` не сверяет `SCHET.json`."""
from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_krug as K, ct_reestr as RE, ct_reg as R, ct_shagi as SH, ct_spec as S, ct_sverka as SV, ct_dvizhok as CD
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant, make_circle, must_raise, synth

RM, SM = "models_v2.gl3v.harj_centr.ct_reestr", "models_v2.gl3v.harj_centr.ct_shagi"
PLANE = {"imya": "T", "forma": [0.5], "lagi": [[1, 2], []], "okno_mes": [66, 60], "k_up": [1.0]}


@pytest.fixture(scope="module")
def panel():
    return synth(0.5, (1, 2), end="2019-12-31")


@pytest.fixture(scope="module")
def refs(panel):
    """Ряды клетки по умолчанию на синтетической панели — «готовые ряды K11.Jl15» для контроля (механика порядка, не побитность на реальных данных: она — в test_gl3v_harj_centr_default)."""
    c, out = S.default_cell(), {}
    for h in S.HORIZONS:
        out[f"K11.Jl15.h{h}.dev.parquet"] = CD.forecast(panel, c, h, "dev")[0]
        out[f"K11.Jl15.h{h}.full.parquet"] = CD.forecast(panel, c, h, "full")[0]
        out[f"K11.Jl15.T2019_h{h}.parquet"] = CD.run_test(panel, c, h)[0]
    return out


def setup_circle(monkeypatch, root, panel, refs, keep: float = 3.0):
    cells, d = make_circle(monkeypatch, root, plane=PLANE)
    (root / "pod_ref").mkdir(exist_ok=True)
    for name, fr in refs.items():
        fr.to_parquet(root / "pod_ref" / name, index=False)
    monkeypatch.setattr(SH, "LOAD", lambda scope: panel)
    monkeypatch.setattr(K, "KEEP_D", keep)
    return cells, d


def test_pipeline_reg_all_repeat_check(tmp_path, monkeypatch, panel, refs):
    cells, d = setup_circle(monkeypatch, tmp_path, panel, refs, keep=1e9)
    R.cmd_reg(12)
    first = K.cmd_all(12, cells)
    assert first[-1].startswith(("Кандидат", "Кандидата нет")) and (d / "REZULTAT.md").exists() and (d / "OHRANA.json").exists()
    sch = json.loads(RE.schet_file().read_text(encoding="utf-8"))
    k = sch["krugi"]["12"]
    assert sch["nachalo"]["full"] == 330 and sch["nachalo"]["t2019"] == 207 and sch["nachalo"]["pary_t2019_unikalnyh"] == 204
    assert (k["full_v_kruge"], k["full_nakopl"], k["t2019_v_kruge"], k["t2019_nakopl"]) == (12, 342, 12, 219)
    assert (k["t2019_bez_novoj_informacii_v_kruge"], k["t2019_unikalnyh_par_nakopl"]) == (6, 216)  # окно 60 повторяет ряд теста окна 66 у обеих спецификаций
    st = pd.read_csv(d / "STUPENI.csv", dtype={"lagi": str})
    assert len(st) == 4 and st["bez_novoj_informacii_testa"].tolist() == [False, True, False, True] and st["parametrov_na_bumagu"].tolist() == [7, 7, 5, 5]
    assert all(len(list(S.out(12).glob(f"{i}*"))) == 6 for i in st["id"])  # keep = 1e9: ряды хранятся
    before, rows_before = RE.schet_text(), len(RE.read())
    assert K.cmd_all(12, cells)[-1] == "выходы круга уже записаны" and RE.schet_text() == before and len(RE.read()) == rows_before  # повтор счётчик не увеличивает
    assert SV.check(12) == []


def test_check_catches_tampering(tmp_path, monkeypatch, panel, refs):
    cells, d = setup_circle(monkeypatch, tmp_path, panel, refs)
    R.cmd_reg(12)
    K.cmd_all(12, cells)
    assert SV.check(12) == []
    f = RE.schet_file()
    good = f.read_text(encoding="utf-8")
    f.write_text(good.replace('"full_nakopl": 342', '"full_nakopl": 343'), encoding="utf-8")
    assert any("SCHET" in b for b in SV.check(12))
    f.write_text(good, encoding="utf-8")
    reg = RE.path()
    txt = reg.read_text(encoding="utf-8")
    rows = pd.read_csv(reg, dtype=str)
    i = rows[(rows["kind"] == "res") & (rows["scope"] == "full")].index[0]
    rows.loc[i, "value"] = "0.123456"
    rows.to_csv(reg, index=False)
    assert any("реестр" in b for b in SV.check(12))
    reg.write_text(txt, encoding="utf-8")
    shutil.copy(d / "STUPENI.csv", d / "STUPENI.bak")
    (d / "STUPENI.csv").write_text((d / "STUPENI.csv").read_text(encoding="utf-8").replace("K12", "K13", 1), encoding="utf-8")
    assert any("STUPENI" in b for b in SV.check(12))
    shutil.copy(d / "STUPENI.bak", d / "STUPENI.csv")
    assert SV.check(12) == []


def scenario(REm, SHm, root, monkeypatch) -> None:
    """Реестр без движка: два круга, пары, результаты, повторы; проверки счётчика. Для мутантов `REm` / `SHm`."""
    make_circle(monkeypatch, root)
    c12 = [cell(0.5, (1,), 66, 1.0, "K12.a"), cell(0.5, (2,), 66, 1.0, "K12.b")]
    c13 = [cell(0.5, (3,), 66, 1.0, "K13.c")]
    REm.register(12, c12, "card12", "code")
    for c in c12:
        for h in S.HORIZONS:
            assert REm.record(12, c.id, h, "full", 0.5, "s", 1) and REm.record(12, c.t2019_id, h, "test2019", 0.4, f"t{c.id}{h}", 1)
            assert not REm.record(12, c.id, h, "full", 0.5, "s", 1)  # повтор записанного числа — не запись
    rows = REm.read()
    assert sum(r["kind"] == "res" for r in rows) == 12, "повтор увеличил число результатов"
    REm.register(13, c13, "card13", "code")
    for h in S.HORIZONS:
        REm.record(13, "K13.c", h, "full", 0.6, "s", 1)
        REm.record(13, "K13.c.T2019", h, "test2019", 0.4, "t", 0 if h == 1 else 1)
    st = REm.schet(REm.read(), {"full": 330, "t2019": 207, "pary_t2019_unikalnyh": 204})
    assert (st["krugi"]["12"]["full_nakopl"], st["krugi"]["12"]["t2019_nakopl"]) == (336, 213), "итог круга 12 ≠ начало + круг"
    assert (st["krugi"]["13"]["full_nakopl"], st["krugi"]["13"]["t2019_nakopl"], st["krugi"]["13"]["t2019_bez_novoj_informacii_v_kruge"]) == (339, 216, 1), "итог круга 13 ≠ начало + сумма кругов"
    assert st["itogo"] == {"full": 339, "t2019": 216, "t2019_bez_novoj_informacii": 1, "t2019_unikalnyh_par": 204 + 9}
    REm.write_schet()
    assert REm.check_schet() == []
    REm.schet_file().write_text(REm.schet_file().read_text(encoding="utf-8").replace("339", "340"), encoding="utf-8")
    assert REm.check_schet() != [], "--check не заметил подмену SCHET.json"


def test_counters_unit_scenario(tmp_path, monkeypatch):
    scenario(RE, SH, tmp_path, monkeypatch)


def test_view_refuses_unregistered_pair_before_computing(tmp_path, monkeypatch):
    make_circle(monkeypatch, tmp_path)
    calls = []

    def make():
        calls.append(1)
        return 0.5, "s", 1

    must_raise(SystemExit, SH.view, 12, "K12.nope", 1, "full", make)
    assert not calls
    RE.register(12, [cell(0.5, (1,), 66, 1.0, "K12.a")], "c", "k")
    assert SH.view(12, "K12.a", 1, "full", make) == (0.5, 1) and SH.view(12, "K12.a", 1, "full", make) == (0.5, 1)
    assert sum(r["kind"] == "res" for r in RE.read()) == 1
    must_raise(SystemExit, SH.view, 12, "K12.a", 1, "full", lambda: (0.7, "s", 1))  # пересчёт не повторил записанное число


def check_unregistered(SHm, root, monkeypatch) -> None:
    make_circle(monkeypatch, root)
    calls = []
    try:
        SHm.view(12, "K12.nope", 1, "full", lambda: calls.append(1) or (0.5, "s", 1))
    except SystemExit:
        pass
    assert not calls, "число посчитано без регистрации пары"


def test_mutant_view_without_registration_check(tmp_path, monkeypatch):
    m = load_mutant(SM, "    if not RE.has_reg(cid, h, rows):\n        S.die(f\"пара ({cid}, h{h}) не зарегистрирована до счёта: число не считается\")\n", "", "noreg")
    check_unregistered(SH, tmp_path / "a", monkeypatch)
    assert killed_assert(lambda: check_unregistered_mut(m, tmp_path / "b", monkeypatch))


def check_unregistered_mut(m, root, monkeypatch) -> None:
    make_circle(monkeypatch, root)
    calls = []
    try:
        m.view(12, "K12.nope", 1, "full", lambda: calls.append(1) or (0.5, "s", 1))
    except (SystemExit, Exception):  # noqa: BLE001 — без проверки регистрации запись всё равно отказывает, но число уже посчитано
        pass
    assert not calls, "число посчитано без регистрации пары"


@pytest.mark.parametrize("old,new,tag", [("        if result(cid, h, scope, have) is not None:\n            return False\n", "        if False:\n            return False\n", "dup"),
                                         ('full, t, uniq, bez_n, seen, krugi = start["full"], start["t2019"], start["pary_t2019_unikalnyh"], 0, set(), {}', 'full, t, uniq, bez_n, seen, krugi = 0, 0, 0, 0, set(), {}', "nostart"),
                                         ('    return [] if f.read_text(encoding="utf-8") == schet_text() else ["SCHET.json не равен выводу из реестра и POD/SCHET.json"]', "    return []", "nocheck")])
def test_mutants_of_counters_caught(tmp_path, monkeypatch, old, new, tag):
    m = load_mutant(RM, old, new, tag)
    scenario(RE, SH, tmp_path / "ok", monkeypatch)
    assert killed_assert(scenario, m, SH, tmp_path / tag, monkeypatch)

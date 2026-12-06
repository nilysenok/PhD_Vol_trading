"""Блок 11 (06.12.2026), КП: пакеты `harj_itog2` и `harj_gl3` собирают базовую `K14.L6250.J5-6-8-10-12.W62.U125` по умолчанию. Проверяется: базовая по умолчанию — K14 (K11.Jl15 — строка сравнения); шесть чисел пакета равны `CENTR/K14/STUPENI.csv`
(запись CENTR — шесть знаков) и период до 03.02.2026 — `PERIOD_B.csv`; файлы базовой в `ITOG2/ryady/` побайтно равны `KANDIDAT/ryady/`, 24 файла K11.Jl15 рядом; записка называет верные пути и числа; в текстах нет слова «кандидат» о K14.
Мутанты (каждый обязан быть пойман): базовая по умолчанию — K11.Jl15; подменённый ряд (сумма ряда не равна записи CENTR); искажённое число в таблице шести чисел; нет записи клетки в CENTR; изменённый байт копии ряда; путь в записке заменён на путь K11.Jl15; перепутан знак ряда d_t теста против K11.Jl15.
Данные — готовые ряды `data/regen/gl3v/HARJ/CENTR/KANDIDAT` и пакеты в `docs/plany/harj/` (нет — пропуск)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_b11_kontrol as KT, i2_b11_ryady as BR, i2_b11_zapiska as BZ, i2_komanda as KOM, i2_metr as M, i2_spec as S, i2_vers_info as VI, i2_versiya as VR

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "docs/plany/harj"
BASE, OLD = "K14.L6250.J5-6-8-10-12.W62.U125", "K11.Jl15"
ITOG2 = H / "ITOG2"
needs = pytest.mark.skipif(not (B.DATA[BASE] / f"{BASE}.h1.full.parquet").exists() or not (ITOG2 / "ZAPISKA_CHATAM.md").exists(), reason="нет рядов базовой или пакета")


def default_base_ok(vid: str) -> bool:
    """Базовая по умолчанию — K14 (а не прежняя K11.Jl15); роли названы верно."""
    return vid == BASE and VI.role(vid) == "базовая" and VI.role(OLD) == "прежняя базовая"


def six_ok(tabs: dict, st: dict, tol: float = 5.1e-7) -> bool:
    c = tabs["PERIOD_CHISLA.csv"]
    full, test = c[c["число"] == "full"].set_index("h"), c[c["число"] == "тест 2019"].set_index("h")
    return all(abs(full.loc[h, "до_2025"] - st[f"full_h{h}"]) <= tol and abs(test.loc[h, "до_2025"] - st[f"test2019_h{h}"]) <= tol for h in S.HORIZONS)


def disk_tabs() -> dict:
    return {n: pd.read_csv(ITOG2 / n, comment="#") for n in ("PERIOD_CHISLA.csv", "PERIOD_D.csv", "PERIOD_GODA.csv")}


def test_default_base_is_k14_and_command_routes_to_it(monkeypatch):
    from models_v2.gl3v.harj_gl3 import g3_baza as GB, g3_komanda as GK  # noqa: PLC0415
    from models_v2.gl3v.harj_itog2 import i2_vyhody as OLDV  # noqa: PLC0415

    assert default_base_ok(VI.BASE) and B.BASE == VI.BASE == BASE and B.OLD == OLD and GB.BASE == BASE
    monkeypatch.setattr(B, "check", lambda: 7)
    monkeypatch.setattr(B, "out", lambda: 8)
    monkeypatch.setattr(OLDV, "check", lambda *a, **k: 99)  # прежний путь (движок K11.Jl15) недостижим по умолчанию
    assert KOM.main(["--check"]) == 7 and KOM.main(["--out"]) == 8
    monkeypatch.setattr(GB, "check", lambda: 5)
    assert GK.main(["--check"]) == 5


def test_mutant_default_base_old_is_caught():
    assert not default_base_ok(OLD)


@needs
def test_six_numbers_equal_centr_record_and_period_b():
    st, pb = VI.stupeni(BASE), VI.period_b(BASE)
    tabs = disk_tabs()
    assert six_ok(tabs, st)
    d = tabs["PERIOD_D.csv"].set_index("чтение_период")
    assert abs(d.loc["чтение А, до 2025", "D_%"] - st["D_%"]) <= 1e-4
    c = tabs["PERIOD_CHISLA.csv"]
    full = c[c["число"] == "full"].set_index("h")
    for h in S.HORIZONS:
        assert abs(full.loc[h, "до_03.02.2026"] - pb[pb["h"] == h].iloc[0]["m17_2017_03022026"]) <= 1e-9
    first = (ITOG2 / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert all(f"{st[f'full_h{h}']:.6f}" in first and f"{st[f'test2019_h{h}']:.6f}" in first for h in S.HORIZONS)  # шесть чисел первой строки ITOG.md


@needs
def test_mutant_wrong_six_number_is_caught():
    st, tabs = VI.stupeni(BASE), disk_tabs()
    tabs["PERIOD_CHISLA.csv"].loc[0, "до_2025"] += 1e-3  # искажён h1 full
    assert not six_ok(tabs, st)


@needs
def test_series_files_in_itog2_are_byte_equal_to_kandidat_and_old_files_stay():
    base = sorted((ITOG2 / "ryady").glob(f"HARJ_{BASE}_*"))
    assert len(base) == 24 and len(list((ITOG2 / "ryady").glob(f"HARJ_{OLD}_*"))) == 24
    for f in base:
        assert f.read_bytes() == (H / "KANDIDAT/ryady" / f.name).read_bytes(), f.name
    for f in sorted((ITOG2 / "ryady_2026").glob(f"HARJ_{BASE}_*")):
        assert f.read_bytes() == (H / "KANDIDAT/ryady_2026" / f.name).read_bytes(), f.name
    assert BR.bad_copies(ITOG2) == []


@needs
def test_mutant_changed_byte_in_copy_is_caught(tmp_path):
    for sub in ("ryady", "ryady_2026"):
        shutil.copytree(ITOG2 / sub, tmp_path / sub, ignore=shutil.ignore_patterns(f"HARJ_{OLD}_*", "README.md"))
    assert BR.bad_copies(tmp_path) == []
    f = tmp_path / "ryady" / f"HARJ_{BASE}_h1.csv"
    f.write_bytes(f.read_bytes().replace(b"0.", b"1.", 1))
    assert BR.bad_copies(tmp_path) == [f"ryady/{f.name}: не равен файлу KANDIDAT/ryady/"]


def zapiska_problems(text: str, st: dict) -> list:
    """Что не так в записке: нет имени версии, нет пути к существующему файлу ряда, нет шести чисел, называет K11.Jl15 путём рядов базовой."""
    bad = []
    if BASE not in text:
        bad.append("нет имени версии")
    for m in re.finditer(r"`(/[^`]+\.parquet)`", text):
        path = m.group(1)
        if "{" in path:
            path = path.replace("{1,5,22}", "1").replace("{full,T2019}", "full")
        if not Path(path).is_file():
            bad.append(f"нет файла: {path}")
    bullets = [ln for ln in text.splitlines() if ln.startswith("- ")]
    if len(bullets) != 4 or any(f"HARJ_{BASE}_" not in ln for ln in bullets):
        bad.append("пути рядов базовой в записке названы не по K14")
    if "строка сравнения" not in text:
        bad.append("K11.Jl15 без пометки строки сравнения")
    for h in S.HORIZONS:
        if f"{st[f'full_h{h}']:.6f}" not in text or f"{st[f'test2019_h{h}']:.6f}" not in text:
            bad.append(f"нет числа h{h}")
    if not all(f"{n}" in text for n in ("17", "85", "374")):
        bad.append("нет числа снятых строк")
    return bad


@needs
def test_zapiska_names_right_paths_and_numbers():
    text = (ITOG2 / "ZAPISKA_CHATAM.md").read_text(encoding="utf-8")
    st = VI.stupeni(BASE)
    assert zapiska_problems(text, st) == []
    assert len(text.splitlines()) <= 60 and "кандидат" not in text.lower()
    for sub in ("ryady", "ryady_2026"):  # sha256 из записки равны sha256 файлов
        for m in re.finditer(r"(HARJ_K14\S+\.parquet) — ([0-9a-f]{64})", text):
            p = ITOG2 / ("ryady_2026" if "Y2026" in m.group(1) else "ryady") / m.group(1)
            assert BZ.X.sha(p) == m.group(2)


@needs
def test_mutant_zapiska_with_old_path_is_caught():
    text = (ITOG2 / "ZAPISKA_CHATAM.md").read_text(encoding="utf-8")
    st = VI.stupeni(BASE)
    assert zapiska_problems(text.replace(f"HARJ_{BASE}_h{{1,5,22}}.parquet", f"HARJ_{OLD}_h{{1,5,22}}.parquet"), st)
    assert zapiska_problems(text.replace("0.482459", "0.488425"), st)


@needs
def test_no_word_candidate_about_k14_in_base_texts():
    for rel in ("ITOG2/ITOG.md", "GLAVA3/GLAVA3.md", "ITOG2/ZAPISKA_CHATAM.md"):
        t = (H / rel).read_text(encoding="utf-8")
        assert "кандидат" not in t.lower(), rel
        assert "K11.Jl15 — базовая" not in t and "базовая (решение владельца 06.12.2026, блок 11)" in t, rel
    assert "в ряды full входят строки" in (ITOG2 / "ITOG.md").read_text(encoding="utf-8")


@needs
def test_kontrol_is_green_and_mutants_are_caught():
    Z, Z26 = VR.load(BASE, B.DATA[BASE])
    tabs = {**disk_tabs()}
    V = {"k": {"ctl": {"ok": True}}}
    assert KT.kontrol(Z, Z26, tabs, V)["ok"]
    bad = {k: v for k, v in Z.items()}
    bad[("full", 1)] = Z[("full", 1)].assign(f=Z[("full", 1)]["f"] * 1.0001)  # подменённый ряд: сумма ряда не равна записи CENTR
    assert not KT.kontrol(bad, Z26, tabs, V)["ok"]
    assert not KT.kontrol(Z, Z26, tabs, {"k": {"ctl": {"ok": False}}})["ok"]  # строка сравнения не сошлась с контролем
    orig = VI.stupeni
    VI.stupeni = lambda vid: None  # нет записи клетки в CENTR (пустая лента контроля)
    try:
        assert not KT.kontrol(Z, Z26, tabs, V)["ok"]
    finally:
        VI.stupeni = orig


@needs
def test_dm_sign_against_k11_is_old_minus_new():
    """В пакете базовой d_t = потеря K11.Jl15 − потеря K14.W62: разность М17 h1 full равна М17(K11) − М17(K14) из файлов рядов; перепутанный знак ловится."""
    dm = pd.read_csv(ITOG2 / "DM_S_K11.csv", comment="#")
    one = dm[(dm["окно"] == "full 2017–2025") & (dm["h"] == 1) & (dm["вариант"] == "проект")].iloc[0]
    a = M.m17(pd.read_parquet(B.DATA[BASE] / f"{BASE}.h1.full.parquet"))
    b = M.m17(pd.read_parquet(B.DATA[OLD] / f"{OLD}.h1.full.parquet"))
    assert abs(one["разность_М17"] - (b - a)) < 1e-9
    assert not abs(one["разность_М17"] - (a - b)) < 1e-9  # мутант: знак перепутан
    assert VR.dm_ref(BASE) == OLD and VR.dm_ref(VI.SECOND) == BASE and VR.dm_ref(OLD) == BASE
    assert np.isfinite(one["p"])

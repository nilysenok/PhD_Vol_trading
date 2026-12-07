"""HARJ блок 12, находки проверяющих П4 и П5 (тесты; код `models_v2/` и собранные файлы не меняются).
(1) подложенные ошибки к двум замененным тавтологиям (`check_based_scope`, `check_base_name`);
(2) `pr_spravka.check()` только читает: время изменения и sha256 шести рядов `*.bez_isklyucheniya.parquet` прежние; испорченное число в копии `SCHET_SPRAVKA.json` и испорченный/отсутствующий файл ряда — ошибка;
(3) тексты пакета: правило фильтра (степень 0,625, показатель 1,6, две границы, не «F = mu²»), нет «Таблица 3.1» у таблицы по 17 бумагам, наименьшее изменение IRAO, круги с наименьшим зазором, расширяющееся окно точнее базовой.
Каждая проверка текста — функция от текста, на подложенном тексте она обязана падать."""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
from unittest import mock

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, k7_versii as VS
from models_v2.gl3v.harj_okno2 import o2_metriki as MT, o2_spec as OS2
from models_v2.gl3v.harj_pril import pr_spravka as SP, pr_src as R, pr_zh as ZH
from tests.test_gl3v_harj_centr_kit import killed_assert
from tests.test_gl3v_harj_okno2_dm import check_based_scope
from tests.test_gl3v_harj_pril_centr import check_base_name

NAMES = [SP.series_file(k, h).name for k in ("full", "t2019") for h in R.H]
ITOG, P_G, P_B, P_Z, P_ZH, OKNO2, P_A = ("ITOG2/ITOG.md", "PRILOZHENIE/P_g_filtr.md", "PRILOZHENIE/P_b_bumagi.md", "PRILOZHENIE/P_z_irao.md",
                                         "PRILOZHENIE/P_zh_otbor.md", "OKNO2/OKNO2.md", "PRILOZHENIE/P_a_okna.md")


def num(s: str) -> float:
    return float(s.replace(",", ".").replace("−", "-").replace("+", ""))


# ---------- (1) подложенные ошибки к заменённым тавтологиям ----------

def test_based_scope_mutants_are_caught():
    from models_v2.gl3v.harj_okno import ok_spec as OS
    check_based_scope(MT.based)

    @contextlib.contextmanager
    def leaky():  # подмена включена и не снимается
        mock.patch.multiple(OS, BASE=OS2.BASE, IDS=OS2.IDS).start()
        yield
    assert killed_assert(check_based_scope, contextlib.nullcontext), "подмена не действует — не поймано"
    try:
        assert killed_assert(check_based_scope, leaky), "подмена не снимается — не поймано"
    finally:
        mock.patch.stopall()
    assert OS.BASE == "OK.W55"


def test_base_name_mutant_other_id_is_caught():
    check_base_name(VS, R.BASE)
    assert killed_assert(check_base_name, VS, VS.SECOND), "другой id у базы приложения — не поймано"
    assert killed_assert(check_base_name, VS, R.BASE + "x")


# ---------- (2) pr_spravka.check() ----------

def snapshot(d) -> dict:
    return {n: ((d / n).stat().st_mtime_ns, hashlib.sha256((d / n).read_bytes()).hexdigest()) for n in NAMES}


def check_files_unchanged(before: dict, after: dict) -> None:
    for n in NAMES:
        assert after[n][0] == before[n][0], f"время изменения {n} другое"
        assert after[n][1] == before[n][1], f"sha256 {n} другой"


@pytest.fixture(scope="module")
def real_check():
    """Один настоящий вызов `check()`; пересчёт запоминается для проверок на копиях (повторный счёт не нужен)."""
    before, f_before, got = snapshot(R.OUT), SP.FILE.read_bytes(), []
    orig = SP.compute

    def rec():
        got.append(orig())
        return got[0]
    with mock.patch.object(SP, "compute", rec):
        bad = SP.check()
    return {"before": before, "after": snapshot(R.OUT), "bad": bad, "cached": got[0], "file_same": SP.FILE.read_bytes() == f_before}


def run_check(tmp_file, out_dir, cached) -> list:
    with mock.patch.object(SP, "FILE", tmp_file), mock.patch.object(R, "OUT", out_dir), mock.patch.object(SP, "compute", lambda: cached):
        return SP.check()


def test_check_does_not_touch_six_series_files(real_check):
    assert real_check["bad"] == [] and len(NAMES) == 6 and real_check["file_same"], "SCHET_SPRAVKA.json изменён или есть расхождение"
    check_files_unchanged(real_check["before"], real_check["after"])


def test_check_writing_series_is_caught(tmp_path, real_check):
    """Подложенная ошибка — прежнее поведение (пересчёт пишет ряды до сравнения): время изменения / sha меняются, проверка неизменности падает."""
    out = tmp_path / "PRIL"
    shutil.copytree(R.OUT, out)
    for mutant in ("same_bytes", "other_bytes"):
        before = snapshot(out)
        res, free = real_check["cached"]

        def writes():
            for (kind, h), fr in free.items():
                (fr if mutant == "same_bytes" else fr.assign(rv=fr["rv"] * 1.0001)).to_parquet(out / SP.series_file(kind, h).name, index=False)
            return res, free
        with mock.patch.object(R, "OUT", out), mock.patch.object(SP, "compute", writes):
            SP.check()
        assert killed_assert(check_files_unchanged, before, snapshot(out)), f"{mutant}: запись рядов не поймана"


@pytest.mark.parametrize("path,delta", [(("с_исключением", "full", "1"), 1e-3), (("без_исключения", "t2019", "22"), 1e-3), (("с_исключением", "full", "5"), 1e-13)])
def test_check_reports_corrupted_number_in_copy(tmp_path, real_check, path, delta):
    d = json.loads(SP.FILE.read_text(encoding="utf-8"))
    d[path[0]][path[1]][path[2]] += delta
    f = tmp_path / "SCHET_SPRAVKA.json"
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    bad = run_check(f, R.OUT, real_check["cached"])
    assert bad == [f"расхождение: {path[0]}"], bad
    f.write_text(SP.FILE.read_text(encoding="utf-8"), encoding="utf-8")
    assert run_check(f, R.OUT, real_check["cached"]) == []  # контроль: неиспорченная копия чиста


def test_check_reports_corrupted_pairs_and_sha_in_copy(tmp_path, real_check):
    d = json.loads(SP.FILE.read_text(encoding="utf-8"))
    d["пары"]["1"]["pary_iz_obucheniya"] += 1
    d["sha256_рядов_без_исключения"]["full_h1"] = "0" * 64
    f = tmp_path / "SCHET_SPRAVKA.json"
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    assert run_check(f, R.OUT, real_check["cached"]) == ["расхождение: пары", "расхождение: sha256_рядов_без_исключения"]


def test_check_reports_corrupted_or_missing_series_file(tmp_path, real_check):
    out = tmp_path / "PRIL"
    shutil.copytree(R.OUT, out)
    fr = pd.read_parquet(out / NAMES[0])
    fr.loc[fr.index[0], "f"] = fr.loc[fr.index[0], "f"] * 1.5
    fr.to_parquet(out / NAMES[0], index=False)
    (out / NAMES[3]).unlink()
    bad = run_check(SP.FILE, out, real_check["cached"])
    assert bad == [f"файл ряда не равен пересчёту: {NAMES[0]}", f"нет файла ряда: {NAMES[3]}"], bad
    assert CD.series_sha(pd.read_parquet(R.OUT / NAMES[0])) == CD.series_sha(real_check["cached"][1][("full", 1)])


# ---------- (3) тексты ----------

def line_with(t: str, start: str) -> str:
    return next(x for x in t.splitlines() if x.startswith(start))


BAD_F = re.compile(r"(mu|μ|mean)\s*(²|\^2)", re.I)


def check_filter_rule(par: str) -> None:
    """Правило базовой: степень 0,625 и показатель 1,6, обе границы (нижняя lo, верхняя 1,25 · hi), замена не квадратом."""
    assert "0,625" in par and "mean^1,6" in par and "1/0,625" in par, "нет степени 0,625 / показателя 1,6"
    assert "ŷ < lo" in par and "1,25 · hi" in par and "нижн" in par and "верхн" in par, "названа не каждая из двух границ"
    assert not BAD_F.search(par), "в правиле базовой стоит квадрат среднего"
    assert "не квадрат" in par or "а не квадрат" in par


def test_filter_rule_in_itog_and_p_g_names_power_exponent_and_both_bounds():
    itog, pg = R.text(ITOG), R.text(P_G)
    check_filter_rule(line_with(itog, "**Правило фильтра базовой**"))
    check_filter_rule(line_with(pg, "Правило базовой:"))
    assert not BAD_F.search(itog), "в ITOG.md есть «F = mu²»"
    for ln in pg.splitlines():  # в P_g «F = mu²» — только цитата правила шкалы корня, помеченная как не относящаяся к базовой
        if BAD_F.search(ln):
            assert "sqrt" in ln and "к базовой не относится" in ln, ln[:120]


def test_filter_rule_mutants_are_caught():
    par = line_with(R.text(P_G), "Правило базовой:")
    check_filter_rule(par)
    for old, new in (("mean^1,6", "mu²"), ("1,25 · hi", "hi"), ("0,625", "0,5"), (", не квадрат", ""), ("ŷ < lo", "ŷ ≤ 0")):
        assert old in par and killed_assert(check_filter_rule, par.replace(old, new)), old
    assert killed_assert(check_filter_rule, par + " Значение замены F = mu².")


T31 = re.compile(r"таблиц\w*\s*3[.,]\s*1(?![\d])", re.I)


def check_no_table31(t: str) -> None:
    assert not T31.search(t), "таблица по 17 бумагам названа «Таблица 3.1»"


def test_table31_not_named_in_itog_and_p_b():
    itog, pb = R.text(ITOG), R.text(P_B)
    check_no_table31(itog)
    check_no_table31(pb)
    assert "## 2. QLIKE по 17 бумагам" in itog and "Таблица П.б.1" in pb  # таблица по 17 бумагам на месте, названа иначе
    assert killed_assert(check_no_table31, itog.replace("## 2. QLIKE по 17 бумагам", "## 2. Таблица 3.1: QLIKE по 17 бумагам"))
    assert killed_assert(check_no_table31, pb.replace("Таблица П.б.1", "Таблица 3.1"))


LAB = re.compile(r"h(\d+) (full|т2019)")


def irao_changes() -> dict:
    d = json.loads(SP.FILE.read_text(encoding="utf-8"))
    return {f"h{h} {'full' if k == 'full' else 'т2019'}": d["без_исключения"][k][h] / d["с_исключением"][k][h] - 1 for k in ("full", "t2019") for h in ("1", "5", "22")}


def check_irao_extremes(text: str, ch: dict) -> None:
    m = re.search(r"от \+([\d,]+) % \(([^)]+)\) до \+([\d,]+) % \(([^)]+)\)", text)
    assert m, "нет фразы «от … (…) до … (…)»"
    lo, hi = min(ch, key=ch.get), max(ch, key=ch.get)
    assert (m.group(2), m.group(4)) == (lo, hi), f"названы {m.group(2)}, {m.group(4)}; по неокруглённым {lo}, {hi}"
    assert num(m.group(1)) == round(100 * ch[lo], 1) and num(m.group(3)) == round(100 * ch[hi], 1)


def test_irao_smallest_and_largest_change_by_unrounded_numbers():
    ch, t = irao_changes(), R.text(P_Z)
    assert len({round(100 * v, 1) for v in ch.values()}) < len(ch), "нет совпадений при округлении — тест не отличает округлённое от неокруглённого"
    check_irao_extremes(t, ch)
    t3 = t.split("Таблица П.з.3")[1].split("Таблица П.з.4")[0]
    rows = {m.group(1): m.group(2) for m in re.finditer(r"^\| (h\d+ [^|]+?) \| [^|]+ \| [^|]+ \| ([^|]+) \|$", t3, re.M)}
    assert set(rows) == set(ch) and all(num(rows[k]) == round(100 * ch[k], 1) for k in ch), rows
    wrong = t.replace("(h22 full)", "(h5 full)")  # h5 full и h22 full округляются до +2,5; наименьшее — h22 full
    assert "(h5 full)" in wrong and killed_assert(check_irao_extremes, wrong, ch)
    assert killed_assert(check_irao_extremes, t.replace("до +17,0 % (h1 т2019)", "до +8,1 % (h22 т2019)"), ch)


def gaps() -> tuple:
    st = ZH.stamps()
    g = {n: (v["reg"] - v["commit"]).total_seconds() for n, v in st.items()}
    m = min(g.values())
    return int(m), sorted(n for n, x in g.items() if x == m)


def check_gap_named(text: str, secs: int, circles: list) -> None:
    m = re.search(r"наименьший зазор[^—]*— (\d+) с \(круг\w* ([\d, ]+)\)", text)
    assert m, "нет фразы о наименьшем зазоре"
    assert int(m.group(1)) == secs and sorted(int(x) for x in m.group(2).split(",")) == circles, f"названы {m.group(2)}; по данным {circles}"


def test_gap_all_circles_with_smallest_gap_are_named():
    secs, circles = gaps()
    assert len(circles) > 1, "наименьший зазор у одного круга — тест не проверяет перечисление"
    t = R.text(P_ZH)
    check_gap_named(t, secs, circles)
    assert killed_assert(check_gap_named, t.replace("(круги 14, 15, 16)", "(круг 14)"), secs, circles)
    assert killed_assert(check_gap_named, t.replace("(круги 14, 15, 16)", "(круги 15, 16)"), secs, circles)


EXP = re.compile(r"[Рр]асширяющееся окно точнее базовой за 2017–2025 на ([\d,]+)–([\d,]+) % \(h1 / h5 / h22: ([\d,]+) / ([\d,]+) / ([\d,]+) %\)")


def ras_pct() -> list:
    m = pd.read_csv(R.HARJ / "OKNO2/OKNO2_M17.csv", comment="#")
    a = m[(m["period"] == "A")].set_index(["okno", "h"])["m17"]
    return [100 * (1 - a[(OS2.RAS, h)] / a[(OS2.BASE, h)]) for h in R.H]


def check_expanding(text: str, table: list) -> None:
    m = EXP.search(text)
    assert m, "нет фразы «расширяющееся окно точнее базовой за 2017–2025 на …»"
    got = [num(x) for x in m.groups()]
    assert got[2:] == [round(x, 1) for x in table], f"в фразе {got[2:]}, в таблице {table}"
    assert (got[0], got[1]) == (min(got[2:]), max(got[2:]))


def test_expanding_window_phrase_in_okno2_and_p_a_equals_table():
    pct = ras_pct()
    assert all(x > 0 for x in pct), "расширяющееся окно не точнее базовой — фраза неверна по данным"
    okno2, pa = R.text(OKNO2), R.text(P_A)
    sec10 = okno2.split("## 10. Вывод")[1]
    check_expanding(sec10, pct)
    check_expanding(pa, pct)
    row = re.findall(r"\| [\d,]+ −([\d,]+)", line_with(pa, "| расшир. |"))  # проценты в строке таблицы П.а.1 («число ±%», у расширяющегося минус)
    assert [num(x) for x in row[:3]] == [round(x, 1) for x in pct], row
    assert killed_assert(check_expanding, sec10.replace("8,6 / 5,2 / 7,2", "8,6 / 5,2 / 7,3"), pct)
    assert killed_assert(check_expanding, pa.replace("расширяющееся окно точнее базовой", "расширяющееся окно хуже базовой"), pct)

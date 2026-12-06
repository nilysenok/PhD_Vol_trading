"""Т-007, Л35: сводка на круг 11 и `cel.py --itog3` — известные ответы на синтетике и сверка файлов.
Синтетика: ряд, в котором весь доход — в 2023 году (без 2023 года доходность 0, Шарп ≤ 0); ряд с постоянной дневной доходностью (без 2023 года: сумма оставшихся дней / (годы − 1)); выбор лучшей пары `dv`
(пара `exd` с меньшей мерой не выбирается); попытки сводки — все строки реестра всех кругов, не по константе.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): 2023 год не выброшен; число лет не уменьшено; лучшей выбрана пара `exd`; ширина таблицы больше 60; попытки по кругам 1–10.
Тест в сеть и к барам ворот не ходит (читаются реестр и СОХРАНЁННЫЕ ряды открытий из репозитория; журнал и документ — во временной папке)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_itog3 as I3  # noqa: E402
import cel_itog3_calc as C3  # noqa: E402
import cel_itog3_doc as DOC  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as S3  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402

KR = pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))
G0 = 0.002


def wide(g_of, pos_of):
    """Wide на сессиях 03.01.2022 … 03.02.2026 (будни): доходность дня g_of(даты), позиция pos_of(даты) — одинаковые у 17 бумаг, комиссии нет."""
    d = pd.bdate_range("2022-01-03", "2026-02-03")
    n = len(d)
    g, p = np.asarray(g_of(d), float), np.asarray(pos_of(d), float)
    E = np.zeros((n, M.NT))
    E[1, :] = 1.0
    return M.Wide(dates=d.values.astype("datetime64[D]"), P=np.tile(p[:, None], (1, M.NT)), G=np.tile(g[:, None], (1, M.NT)), C=np.zeros((n, M.NT)), Ct=np.zeros((n, M.NT)), E=E,
                  M=np.ones((n, M.NT), bool))


def all_2023():
    """Весь доход — в 2023 году: позиция и доходность только в 2023."""
    return wide(lambda d: np.where(d.year == 2023, G0, 0.0), lambda d: (d.year == 2023).astype(float))


def const_gain():
    return wide(lambda d: np.full(len(d), G0), lambda d: np.ones(len(d)))


def check_zero_without_2023(fn):
    """Известный ответ: без 2023 года доходность 0 и Шарп ≤ 0; выброшены сессии 2023 года."""
    v = fn(all_2023(), KR, "S3", K.MAIN)
    assert v["removed"] > 0 and abs(v["ret_k"]) < 1e-9 and v["sharpe"] <= 0 and v["expo"] == 0


def check_years_reduced(fn):
    """Известный ответ: постоянная доходность — «в год» = сумма оставшихся дней / (календарные годы − 1); число лет в результате на 1 меньше."""
    w = const_gain()
    v = fn(w, KR, "S3", K.MAIN)
    years = next(y for k, _, _, y in K.PERIODS if k == K.MAIN)
    kept = int(((pd.DatetimeIndex(w.dates).year != 2023) & M.rows_of(w, "2022-01-03", "2026-02-03")).sum())
    assert v["ses"] == kept and v["years"] == pytest.approx(years - 1)
    assert v["ret_k"] == pytest.approx(round(kept * G0 * 100 / (years - 1), 2), abs=1e-9)


def test_without_2023_known_answers():
    check_zero_without_2023(C3.values_without)
    check_years_reduced(C3.values_without)
    full = C3.values_without(all_2023(), KR, "S3", K.MAIN, year=None)
    assert full["removed"] == 0 and full["ret_k"] > 1 and full["sharpe"] > 0                      # с 2023 годом доход есть


def test_mutation_2023_not_dropped():
    assert caught(check_zero_without_2023, lambda w, kr, s, key: C3.values_without(w, kr, s, key, year=None))


def test_mutation_years_not_reduced(monkeypatch):
    orig = K.stats_kal
    monkeypatch.setattr(K, "stats_kal", lambda w, rows, years, min_n=30: orig(w, rows, None if years is None else years + 1, min_n))
    assert caught(check_years_reduced, C3.values_without)


def test_pair_values_match_kmap_when_nothing_dropped():
    """Без выбрасывания год-функция воспроизводит `vorota_k.csv` открытия 27 по сохранённым рядам (значения — тем же кодом, что у сводки)."""
    import chest_lib as CL
    inp = I3.inputs(27)
    ws = {s: inp["saved"][s][0] for s in K.STRATS}
    got = C3.without_pair(ws, CL.kr_diss(), K.MAIN, year=None)
    want = C3.from_k(inp["kmap"]["27"][K.MAIN])
    for s in K.STRATS:
        for k in ("sharpe", "ret_k", "expo", "tpy_k", "dd", "wr_t", "mera_k"):
            assert got[s][k] == pytest.approx(want[s][k], abs=2e-3), (s, k)
    assert got["planka"] == want["planka"] and got["mera_pair"] == pytest.approx(want["mera_pair"], abs=1e-3)


# ───────────── лучшая пара dv ─────────────
def pairs():
    names = [("a+exd", "b+exd", 0.10), ("c+dv", "d+dv", 0.30), ("e+dv", "f+exd", 0.05), ("g", "h", 0.01), ("i+dv", "j+dv", 0.30)]
    rows = [{"num": str(i + 1), "s3": a, "s4": b} for i, (a, b, _) in enumerate(names)]
    kmap = {str(i + 1): {K.MAIN: {"mera_pair_k": str(m)}} for i, (_, _, m) in enumerate(names)}
    return rows, kmap


def check_best_dv(fn):
    rows, kmap = pairs()
    assert fn(rows, kmap) == 2                                    # `exd` и пары без дивидендов с меньшей мерой не выбираются; равенство мер — раньше (2, не 5)


def test_best_dv_pair_known_answer():
    check_best_dv(S3.best_dv_num)
    with pytest.raises(ValueError):
        S3.best_dv_num([{"num": "1", "s3": "a+exd", "s4": "b+dv"}], {"1": {K.MAIN: {"mera_pair_k": "0.1"}}})


def test_mutation_best_is_exd_pair(monkeypatch):
    monkeypatch.setattr(S3, "is_dv_pair", lambda r: True)
    assert caught(check_best_dv, S3.best_dv_num)


def test_twin_exd_and_reference_marks():
    rows = [{"num": "1", "s3": "a+dv", "s4": "b+dv"}, {"num": "2", "s3": "a+exd", "s4": "b+exd"}, {"num": "3", "s3": "a+exd", "s4": "c+exd"}]
    assert I3.twin_num(rows, rows[0]) == 2 and I3.twin_num(rows, rows[1]) is None and I3.twin_num([rows[0], rows[2]], rows[0]) is None
    km = {r["num"]: {K.MAIN: {"mera_pair_k": "0.4", "planka_k": "1"}} for r in rows}
    assert [x.split()[-1] for x in S3.ref_lines(rows, km)[1:]] == ["да", "справочно", "справочно"]


# ───────────── сводка: попытки по всем кругам ─────────────
def check_attempts_all_rounds(reestr):
    assert len(reestr) == len(pd.read_csv(R.REESTR))


def test_svod_reads_all_rounds_of_reestr():
    check_attempts_all_rounds(SV.read_reestr_all())
    assert caught(check_attempts_all_rounds, R.read_reestr(last_krug=10))                          # мутация: круги 1–10 — попыток меньше
    lines, att = SV.attempts_table(SV.read_reestr_all(), 47)
    assert att == len(pd.read_csv(R.REESTR)) + SV.T003 and f"итого: попыток {att}" in lines[-3]


# ───────────── документ и команда ─────────────
FROZEN = 47        # срез открытий, на котором закреплены известные ответы (лучшая пара dv — открытие 27); число строк файлов, дополняемых дальше, константой не ставится


def cut(src, dst, upto=FROZEN):
    """Копия csv с открытиями 1–`upto` (столбец num)."""
    with open(src, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        head, rows = rd.fieldnames, [r for r in rd if int(r["num"]) <= upto]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Срез файлов ворот по открытиям 1–47 во временной папке (в `cel_vorota.VOROTA`; ряды открытий — из репозитория, они дополняются, но прежние не меняются)."""
    d = tmp_path / "srez"
    d.mkdir()
    for name in ("vorota.csv", K.NAME, BD.NAME):
        cut(R.CEL / name, d / name)
    monkeypatch.setattr(V, "VOROTA", d / "vorota.csv")
    return d


def best_dv_independent():
    """Лучшая пара `dv` по текущим файлам, посчитанная без кода сводки: наименьшая `mera_pair_k` основного периода среди открытий с `+dv` в обеих точках (равенство — раньше)."""
    with open(R.CEL / "vorota.csv", newline="", encoding="utf-8") as f:
        dv = {r["num"] for r in csv.DictReader(f) if r["s3"].endswith("+dv") and r["s4"].endswith("+dv")}
    with open(R.CEL / K.NAME, newline="", encoding="utf-8") as f:
        vals = [(round(float(r["mera_pair_k"]), 9), int(r["num"])) for r in csv.DictReader(f) if r["period"] == K.MAIN and r["num"] in dv]
    return min(vals)[1]


def run_cmd(tmp_path, nomer=None):
    j = tmp_path / "ustoj.csv"
    if not j.exists():     # копия журнала без строк Л35 (их допишет команда: счёт строк — от этой копии, не от состояния файла в репозитории)
        lines = (R.CEL / "ustoj_prosmotry.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        j.write_text("".join(x for i, x in enumerate(lines) if i == 0 or "Л35:" not in x), encoding="utf-8")
    out = tmp_path / "CEL_ITOG3.md"
    ctx = I3.cmd_itog3(nomer, out, j, "2026-12-06 00:00:00")
    return ctx, out.read_text(encoding="utf-8"), j


def check_width(text):
    assert I3.wide_lines(text) == []


def test_itog3_doc_known_content_and_width(tmp_path, frozen):
    ctx, text, j = run_cmd(tmp_path)                                                                 # срез открытий 1–47: лучшая пара dv — открытие 27
    assert ctx["num"] == 27 and len(ctx["rows"]) == FROZEN and "обе точки `+dv`" in text and "## 3. Без сессий 2023 года" in text and "Двойник `exd` не открыт" in text
    check_width(text)
    assert ctx["wo_c"][K.MAIN]["S3"]["removed"] == 254 and ctx["wo_c"][K.MAIN]["S3"]["years"] == pytest.approx(3 + 34 / 365)


def test_itog3_doc_in_repo_is_fresh_build_of_current_files(tmp_path):
    ctx, text, j = run_cmd(tmp_path)                                                                 # текущее состояние файлов, без констант
    assert ctx["num"] == best_dv_independent() and len(ctx["rows"]) == len(pd.read_csv(R.CEL / "vorota.csv"))
    check_width(text)
    assert text == (ROOT / "docs" / "plany" / "trend" / "CEL_ITOG3.md").read_text(encoding="utf-8")   # документ в репозитории — свежая сборка


def test_mutation_table_wider_than_60(tmp_path, monkeypatch):
    _, text, _ = run_cmd(tmp_path)
    monkeypatch.setattr(DOC, "HEAD", DOC.HEAD + " " * 20 + "лишнее")
    with pytest.raises(SystemExit):
        I3.cmd_itog3(None, tmp_path / "x.md", tmp_path / "ustoj.csv")                              # команда отказывает: строки шире 60
    assert caught(check_width, text.replace("S3 22-26", "S3 22-26" + " " * 40))                    # проверка ширины ловит широкую строку


def test_journal_rows_written_once(tmp_path, frozen):
    _, _, j = run_cmd(tmp_path)                                                                      # копия журнала без строк Л35: команда дописывает ровно две
    base = len([r for r in CALC.read_journal_all(j) if not r["param"].startswith("Л35:")])
    run_cmd(tmp_path)                                                                                # повторный запуск строк не добавляет
    rows = [r for r in CALC.read_journal_all(j) if r["param"].startswith("Л35:")]
    assert len(CALC.read_journal_all(j)) == base + 2 and {r["strat"] for r in rows} == {"S3", "S4"} and len(rows) == 2
    assert all(r not in CALC.read_journal(j) for r in rows) and len(CALC.read_journal(j)) == 15   # итог Т-004 строки Л35 не видит


def test_nomer_selects_pair_and_rejects_unknown(frozen):
    assert I3.inputs(29)["num"] == 29 and I3.inputs()["num"] == 27
    with pytest.raises(SystemExit):
        I3.inputs(48)                                                                                # на срезе 1–47 открытия 48 нет


def test_nomer_current_files_best_dv_is_independent_minimum():
    assert I3.inputs()["num"] == best_dv_independent() and I3.inputs(29)["num"] == 29
    with pytest.raises(SystemExit):
        I3.inputs(999)

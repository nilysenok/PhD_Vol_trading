"""Т-006, Л29: календарная шкала «в год», два периода рядом, строка января–февраля 2026 — известные ответы на синтетике и сверка файлов.
Синтетика: ряд на 4 календарных года по 300 сессий в году (1200 сессий) и 27 сессий 2026 года: доходность в год = сумма / число КАЛЕНДАРНЫХ лет (а не сумма / (сессий / 252)); доля неполного года 34/365;
разбиение по периодам по датам; строка 2026 без Шарпа, отставаний, меры и планки; ширина строк таблицы ≤ 60.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): деление на сессии / 252; 2026 год в периоде 2022_2025; мера пары берётся по строке 2026; число лет основного
периода = 4; множитель реестра = 1. Тест в сеть и к барам ворот не ходит (читаются реестр и СОХРАНЁННЫЕ ряды открытий из репозитория)."""
import os
import shutil
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_kal as K  # noqa: E402
import cel_kalchk as KC  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_svodk as SK  # noqa: E402
from test_trend_cel import caught  # noqa: E402

KR = pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))
G0 = 0.001
ENTRIES = (10, 400, 700, 900, 1100, 1210)                      # индексы сессий со входом (1210 — в 2026 году)


def synth_dates():
    """2022–2025: первые 300 дней каждого года (с 03.01.2022 в 2022-м); 2026: 27 дней с 04.01."""
    ds = [d for y in (2022, 2023, 2024, 2025) for d in pd.date_range("2022-01-03" if y == 2022 else f"{y}-01-01", periods=300)]
    return ds + list(pd.date_range("2026-01-04", periods=27))


def synth_wide(dates=None, g=G0, noise=0.0, pos=1.0, entries=ENTRIES):
    ds = synth_dates() if dates is None else list(dates)
    d = np.array(ds, dtype="datetime64[D]")
    n = len(d)
    G = np.tile((g + noise * (-1.0) ** np.arange(n))[:, None], (1, M.NT))
    E = np.zeros((n, M.NT))
    E[[i for i in entries if i < n], :] = 1.0
    return M.Wide(dates=d, P=np.full((n, M.NT), pos), G=G, C=np.zeros((n, M.NT)), Ct=np.zeros((n, M.NT)), E=E, M=np.ones((n, M.NT), bool))


# ───────────── число лет ─────────────
def test_calendar_years_known_answers():
    assert K.cal_years(2015, 2021) == 7 and K.cal_years(2015, 2018) == 4 and K.cal_years(2019, 2021) == 3 and K.cal_years(2022, 2025) == 4
    assert K.cal_years(2022, 2026, "2026-02-03") == 4 + 34 / 365                                   # 1 января … 3 февраля включительно — 34 дня
    assert K.cal_years(2023, 2024, "2024-03-01") == 1 + 61 / 366                                    # високосный год — 366 дней
    assert dict((k, y) for k, _, _, y in K.PERIODS) == {"2022_2026": 4 + 34 / 365, "2022_2025": 4.0, "2026": None}


def years_of(key):
    return next(y for k, _, _, y in K.PERIODS if k == key)


# ───────────── известный ответ: доходность в год = сумма / календарные годы ─────────────
def check_kal_values(vals):
    """Постоянная доходность 0,1 % за сессию, позиция 1, 1200 сессий 2022–2025 и 27 сессий 2026."""
    a, b, j = vals["2022_2026"], vals["2022_2025"], vals["2026"]
    assert b["ret_k"] == pytest.approx(G0 * 1200 * 100 / 4, abs=0.006)                               # 30 % в год; делением на сессии / 252 было бы 25,2
    assert a["ret_k"] == pytest.approx(G0 * 1227 * 100 / (4 + 34 / 365), abs=0.006)
    assert b["tpy_k"] == pytest.approx(5 / 4, abs=0.06) and a["tpy_k"] == pytest.approx(6 / (4 + 34 / 365), abs=0.05)
    assert j["ret_per"] == pytest.approx(G0 * 27 * 100, abs=0.006) and j["ntr"] == 1.0                    # январь–февраль: за период, не в год, один вход


def kal_vals(w=None):
    w = synth_wide() if w is None else w
    return {k: K.strat_values(w, KR, "S3", k)[0] for k, *_ in K.PERIODS}


def test_return_per_year_uses_calendar_years_not_sessions_over_252(monkeypatch):
    check_kal_values(kal_vals())
    assert G0 * 1200 * 100 / (1200 / 252) == pytest.approx(25.2)                                          # прежняя шкала дала бы 25,2, календарная — 30,0

    orig = K.stats_kal
    mut_sessions = lambda w, rows, years, min_n=30: orig(w, rows, None if years is None else rows.sum() / 252, min_n)  # noqa: E731
    with monkeypatch.context() as mp:
        mp.setattr(K, "stats_kal", mut_sessions)                                                       # мутант: сессии / 252
        assert caught(lambda: check_kal_values(kal_vals()))


def test_2026_in_2022_2025_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(K, "PERIODS", [K.PERIODS[0], ("2022_2025", "2022-01-03", "2026-02-03", 4.0), K.PERIODS[2]])         # мутант: 2026 год попал в 2022_2025
        assert caught(lambda: check_kal_values(kal_vals()))
        assert K.strat_values(synth_wide(), KR, "S3", "2022_2025")[1] == 1227


def test_main_period_years_equal_four_mutant_is_caught(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(K, "PERIODS", [("2022_2026", "2022-01-03", "2026-02-03", 4.0), *K.PERIODS[1:]])                      # мутант: число лет основного периода = 4
        assert caught(lambda: check_kal_values(kal_vals()))


def test_periods_split_by_dates_at_boundaries():
    ds = pd.to_datetime(["2022-01-02", "2022-01-03", "2025-12-30", "2025-12-31", "2026-01-01", "2026-02-03", "2026-02-04"])
    w = synth_wide(ds, entries=())
    cnt = {k: int(M.rows_of(w, s, e).sum()) for k, s, e, _ in K.PERIODS}
    assert cnt == {"2022_2026": 5, "2022_2025": 3, "2026": 2}                                           # 02.01.2022 — до начала, 04.02.2026 — после конца


# ───────────── строка 2026 ─────────────
def test_2026_row_has_no_sharpe_lags_mera_or_planka_and_empty_tape_is_blank():
    v = kal_vals(synth_wide(noise=0.002))
    j = v["2026"]
    assert all(j[k] is None for k in ("sharpe", "sharpe_kal", "ret_k", "tpy_k", "lag_sharpe", "lag_ret_k", "lag_dd", "lag_wr_t", "mera_k"))
    assert j["ret_per"] is not None and j["ntr"] == 1.0 and j["expo"] == 100.0 and j["dd"] <= 0 and v["2022_2026"]["mera_k"] is not None
    empty = K.strat_values(synth_wide(pd.date_range("2022-01-03", periods=400)), KR, "S3", "2026")                    # пустая лента: нет дней 2026 года
    assert empty[1] == 0 and all(x is None for x in empty[0].values())
    flat = kal_vals(synth_wide(g=0.0, pos=0.0))                                                          # нулевая позиция: нет дней в позиции — wr_t = 0, не NaN
    assert flat["2022_2026"]["wr_t"] == 0.0 and flat["2022_2026"]["expo"] == 0.0 and flat["2022_2026"]["ret_k"] == 0.0


def test_sharpe_calendar_is_reference_and_drawdown_sign():
    v = kal_vals(synth_wide(noise=0.002))
    a = v["2022_2026"]
    assert a["sharpe_kal"] == round(a["sharpe"] * sqrt(1227 / years_of("2022_2026") / 252), 3) and a["sharpe"] != 0
    assert a["dd"] <= 0 and a["dd_port"] <= 0                                                           # просадка — отрицательная (перепутанный знак)
    w = synth_wide(g=0.0, entries=())
    w.G[5, :], w.G[8, :] = -0.01, 0.004                                                                   # падение на 1 %, отскок 0,4 % → просадка бумаги −1 %, портфеля −1 %
    st = K.stats_kal(w, M.rows_of(w, "2022-01-03", "2026-02-03"), 4.0)
    assert st["dd"] == pytest.approx(-1.0, abs=0.01) and M.dd_port(w, M.rows_of(w, "2022-01-03", "2026-02-03")) == pytest.approx(-1.0, abs=0.01)


# ───────────── строки открытия, мера пары ─────────────
def make_opening(tmp_path, noise=0.002):
    root = tmp_path / "vorota" / "1"
    wa, wb = synth_wide(noise=noise), synth_wide(g=0.0007, noise=noise)
    R.save_series(root / "A.parquet", wa, wa, (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-31")))
    R.save_series(root / "B.parquet", wb, wb, (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-31")))
    return {"num": "1", "time": "t", "s3": "A", "s4": "B"}, root


def test_opening_rows_three_periods_pair_measure_from_main_period(tmp_path):
    row, root = make_opening(tmp_path)
    rows = K.opening_rows(row, root, KR)
    assert [r["period"] for r in rows] == ["2022_2026", "2022_2025", "2026"] and [r["n_ses"] for r in rows] == [1227, 1200, 27]
    a = rows[0]
    assert a["mera_pair_k"] == max(a["S3_mera_k"], a["S4_mera_k"]) and a["planka_k"] == M.planka(a["mera_pair_k"], a["S3_sharpe"], a["S4_sharpe"])
    check_2026_blank(rows)


def check_2026_blank(rows):
    assert rows[2]["mera_pair_k"] is None and rows[2]["planka_k"] is None and rows[2]["S3_sharpe"] is None and rows[2]["S4_mera_k"] is None


def check_best_num(best):
    def kr(main, jan):
        return {K.MAIN: {"mera_pair_k": str(main)}, "2022_2025": {"mera_pair_k": "0.5"}, "2026": {"mera_pair_k": str(jan)}}
    kmap = {"1": kr(0.50, 0.10), "2": kr(0.30, 0.90), "3": kr(0.40, 0.20), "4": kr(0.30, 0.00)}
    assert best(kmap) == 2                                                                                # наименьшая мера основного периода; равенство — раньше; строка 2026 не участвует


def test_best_pair_by_main_period_and_not_by_2026_row(monkeypatch, tmp_path):
    check_best_num(SK.best_num_k)
    assert caught(check_best_num, lambda km: min((round(float(d["2026"]["mera_pair_k"]), 9), int(n)) for n, d in km.items())[1])        # мутант: мера пары по строке 2026
    assert caught(check_best_num, lambda km: min((round(float(d["2022_2025"]["mera_pair_k"]), 9), int(n)) for n, d in km.items())[1])  # мутант: период «как в печати»
    row, root = make_opening(tmp_path)
    with monkeypatch.context() as mp:                                                                     # мутант: строке «2026» считается мера (окно с 2025 года — хватает сессий на Шарп)
        mp.setattr(K, "PERIODS", [*K.PERIODS[:2], ("2026", "2025-01-01", "2026-02-03", 1.0)])
        assert caught(check_2026_blank, K.opening_rows(row, root, KR))


def test_backfill_k_appends_only_missing_openings_and_is_idempotent(tmp_path):
    row, root = make_opening(tmp_path)
    vor = tmp_path / "vorota.csv"
    vor.write_text("num,time,s3,s4\n1,t,A,B\n", encoding="utf-8")
    assert K.backfill_k(vor, kr=KR) == 1
    first = (tmp_path / K.NAME).read_text(encoding="utf-8")
    assert K.backfill_k(vor, kr=KR) == 0 and (tmp_path / K.NAME).read_text(encoding="utf-8") == first      # повтор ничего не меняет
    assert len(first.splitlines()) == 4 and first.splitlines()[0].split(",") == K.HEAD
    shutil.copytree(root, tmp_path / "vorota" / "2")
    vor.write_text("num,time,s3,s4\n1,t,A,B\n2,t,A,B\n", encoding="utf-8")
    assert K.backfill_k(vor, kr=KR) == 1 and (tmp_path / K.NAME).read_text(encoding="utf-8").startswith(first)  # прежние строки не менялись, добавлены три


# ───────────── реестр ─────────────
def reestr_frame():
    return pd.DataFrame({"name": ["a", "b"], "strat": ["S3", "S4"], "krug": [1, 1], "ret": [5.0, 10.0], "tpy": [4.0, 2.0], "lag_sharpe": [0.2, 0.5], "lag_dd": [0.0, 0.0], "lag_wr_t": [0.1, 0.0]})


def check_kal_values_registry(factor):
    df = reestr_frame()
    out = K.kal_values(df, factor(np.full(17, 2 * 252 * 7.0)))                                            # 3528 дней за 7 лет: множитель 2
    assert out["ret_k"] == {"a": 10.0, "b": 20.0} and out["tpy_k"] == {"a": 8.0, "b": 4.0}
    assert out["mera_k"]["a"] == pytest.approx(r10((16.4 - 10.0) / 16.4)) and out["mera_k"]["b"] == 0.5     # отставание по доходности — по ret_k
    assert out["K_k"]["a"] == out["K_k"]["b"] == pytest.approx(r10((out["mera_k"]["a"] + 0.5) / 2))


def r10(x):
    return float(f"{x:.10g}")


def test_registry_columns_known_answer_and_factor_mutant(monkeypatch):
    monkeypatch.setattr(K.W, "neighbours_of", lambda n, k: {"a": ["b"], "b": ["a"]}[n])
    check_kal_values_registry(K.dev_factor)
    assert caught(check_kal_values_registry, lambda days: 1.0)                                            # мутант: множитель 1 (ret_k = ret)


def test_registry_kal_columns_equal_recompute_and_old_columns_untouched():
    df = R.read_reestr(last_krug=None)
    assert len(df) == 1050 and list(df.columns[:35])[:3] == ["num", "name", "strat"] and list(df.columns[-4:]) == ["ret_k", "tpy_k", "mera_k", "K_k"]
    want = K.kal_values(df, K.dev_factor())
    for c, v in want.items():
        assert max(abs(df[c] - df["name"].map(v))) < 1e-9
    assert K.dev_factor() == pytest.approx(1764.4117647 / 252 / 7, rel=1e-9)                              # 1765 сессий (IRAO — 1755): среднее / 252 / 7


def test_registry_old_columns_bytewise_unchanged_after_adding_kal_columns():
    """Без четырёх новых столбцов строки 0–893 реестра равны коммиту 6b872b4db (хэш — как в `test_trend_cel8`); у первых 1050 строк данных прежний текст — префикс строки (коммит 9cc03e269 сверен при сдаче); дозаписанные строки — с тем же числом полей."""
    raw = R.REESTR.read_bytes().split(b"\n")
    assert raw[-1] == b"" and len(raw) - 1 >= 1051
    check_registry_old_columns(raw[:-1])


def check_registry_old_columns(lines):
    """Строки реестра (заголовок + данные): первые 1051 — прежняя сверка; все — по 39 полей."""
    import csv
    import hashlib
    import io
    assert len(lines) >= 1051
    cut = [ln.rsplit(b",", 4)[0] for ln in lines[:1051]]
    assert hashlib.sha256(b"\n".join(cut[:894]) + b"\n").hexdigest() == "673dc48a48bf27cf485136bec33150550ca6affc6f0a9cadff9a7d33161d3720"
    assert {len(next(csv.reader(io.StringIO(ln.decode())))) for ln in lines} == {39} and {len(next(csv.reader(io.StringIO(ln.decode())))) for ln in cut} == {35}    # 35 прежних + 4 новых


def test_registry_old_columns_guard_catches_changed_old_field_and_short_added_row():
    lines = R.REESTR.read_bytes().split(b"\n")[:-1]
    assert not caught(check_registry_old_columns, lines)
    old = list(lines)
    old[500] = old[500].replace(b",", b";", 1)                                                             # мутант: изменено прежнее поле в строке 1–1050
    assert caught(check_registry_old_columns, old)
    assert caught(check_registry_old_columns, lines + [lines[-1].rsplit(b",", 1)[0]])                     # мутант: дозаписанная строка с другим числом полей
    assert caught(check_registry_old_columns, lines[:1050])                                               # мутант: меньше 1051 строки


# ───────────── файлы открытий и сверка ─────────────
def real_pair(tmp_path, mutate=None):
    """Копия `vorota.csv`, `vorota_dop.csv`, `vorota_k.csv` во временную папку; сохранённые ряды — ссылкой."""
    cel = R.CEL
    for n in ("vorota.csv", "vorota_dop.csv"):
        shutil.copy(cel / n, tmp_path / n)
    os.symlink(cel / "vorota", tmp_path / "vorota")
    text = (cel / K.NAME).read_text(encoding="utf-8")
    (tmp_path / K.NAME).write_text(mutate(text) if mutate else text, encoding="utf-8")
    return tmp_path


def check_real(tmp_path, mutate=None):
    import cel_vorota as V
    d = real_pair(tmp_path, mutate)
    return KC.check_vorota_k(d / "vorota.csv", d / K.NAME, V.read_dop(d / V.DOP_NAME)[1], KR_DISS())


def KR_DISS():
    import chest_lib as CL
    return CL.kr_diss()


def check_openings_three_periods(rows, n_openings):
    """Строк ровно 3 на открытие; у каждого открытия подряд три периода в порядке `2022_2026`, `2022_2025`, `2026`."""
    names = [p[0] for p in K.PERIODS]
    assert names == ["2022_2026", "2022_2025", "2026"] and len(rows) == 3 * n_openings
    assert len({r["num"] for r in rows}) == n_openings
    for i in range(n_openings):
        assert [r["period"] for r in rows[3 * i:3 * i + 3]] == names and len({r["num"] for r in rows[3 * i:3 * i + 3]}) == 1


def test_vorota_k_file_all_openings_x_3_periods_equals_recompute_and_old_files(tmp_path):
    rows = K.read_csv_rows(R.CEL / K.NAME)
    n_open = len(K.read_csv_rows(R.CEL / "vorota.csv"))
    assert n_open >= 17
    check_openings_three_periods(rows, n_open)                                                             # число строк = 3 × число строк `vorota.csv`
    (tmp_path / "ok").mkdir()
    assert check_real(tmp_path / "ok") == []                                                               # Шарп, экспозиция, просадка, wr_t, dd_port равны `vorota.csv` / `vorota_dop.csv` — по ВСЕМ открытиям


# «стало» из `div_vtbr_popravka.md`, раздел 4 (исправлен счёт входов в первый день окна 2026), открытия 1–17
NTR_2026_FIXED = {
    (1, "S4_ntr"): 0.941176470588, (2, "S4_ntr"): 0.941176470588, (5, "S3_ntr"): 1.75, (8, "S3_ntr"): 2.0,
    (10, "S3_ntr"): 2.0, (11, "S3_ntr"): 2.0, (12, "S3_ntr"): 2.33333333333, (13, "S3_ntr"): 1.5,
    (14, "S3_ntr"): 2.0, (15, "S3_ntr"): 1.66666666667, (16, "S3_ntr"): 1.5,
}


def check_first_17_unchanged(current_text, old_text):
    """Открытия 1–17 (51 строка) и заголовок равны коммиту 60b71d35a побайтно как текст, кроме 11 ячеек `ntr`
    строк периода 2026 (см. `NTR_2026_FIXED`): они равны «стало» с допуском 1e-9."""
    old, cur = old_text.splitlines(), current_text.splitlines()
    assert len(old) == 52 and len(cur) >= 52 and cur[0] == old[0]
    head = old[0].split(",")
    checked = set()
    for lo, lc in zip(old[1:52], cur[1:52]):
        ro, rc = lo.split(","), lc.split(",")
        assert len(ro) == len(rc) == len(head)
        for name, a, b in zip(head, ro, rc):
            key = (int(ro[0]), name)
            if ro[head.index("period")] == "2026" and key in NTR_2026_FIXED:
                assert abs(float(b) - NTR_2026_FIXED[key]) <= 1e-9, (key, b)
                checked.add(key)
            else:
                assert a == b, (key, ro[head.index("period")], a, b)
    assert checked == set(NTR_2026_FIXED)


def set_cell(text, line, name, value):
    """Копия текста файла с заменой ячейки `name` в строке `line` (с 0; 0 — заголовок)."""
    lines = text.splitlines()
    cells = lines[line].split(",")
    cells[lines[0].split(",").index(name)] = value
    lines[line] = ",".join(cells)
    return "\n".join(lines) + "\n"


def old_vorota_k():
    import subprocess
    got = subprocess.run(["git", "show", "60b71d35a:docs/plany/trend/cel/vorota_k.csv"], cwd=R.D.ROOT, capture_output=True)
    if got.returncode:
        pytest.skip("коммит 60b71d35a недоступен")
    return got.stdout.decode("utf-8")


def test_vorota_k_first_17_openings_unchanged_since_commit_60b71d35a():
    check_first_17_unchanged((R.CEL / K.NAME).read_text(encoding="utf-8"), old_vorota_k())


def test_vorota_k_guards_catch_changed_old_row_and_two_period_opening():
    old = old_vorota_k()
    cur = (R.CEL / K.NAME).read_text(encoding="utf-8")
    lines = cur.splitlines()
    assert not caught(check_first_17_unchanged, cur, old)
    assert not caught(check_first_17_unchanged, cur + "99,x\n", old)                                       # дозапись после 51 строки допустима
    assert caught(check_first_17_unchanged, "\n".join(lines[:5] + [lines[5].replace(",", ";", 1)] + lines[6:]), old)   # мутант: изменена прежняя строка
    assert caught(check_first_17_unchanged, "\n".join(lines[:51]), old)                                   # мутант: нет последней прежней строки
    assert caught(check_first_17_unchanged, old, old)                                                      # мутант: «было» вместо «стало» везде
    assert caught(check_first_17_unchanged, set_cell(cur, 15, "S3_ntr", "1.5"), old)                       # мутант: «было» вместо «стало» в одной ячейке (открытие 5)
    assert caught(check_first_17_unchanged, set_cell(cur, 15, "S3_ntr", "1.7500001"), old)                 # мутант: «стало» вне допуска 1e-9
    assert not caught(check_first_17_unchanged, set_cell(cur, 15, "S3_ntr", "1.7500000000001"), old)       # внутри допуска — не ошибка
    assert caught(check_first_17_unchanged, set_cell(cur, 13, "S3_ntr", "9"), old)                         # мутант: ntr в строке 2022_2026
    assert caught(check_first_17_unchanged, set_cell(cur, 14, "S3_ntr", "9"), old)                         # мутант: ntr в строке 2022_2025
    assert caught(check_first_17_unchanged, set_cell(cur, 15, "S4_ntr", "9"), old)                         # мутант: другой ntr строки 2026 того же открытия
    assert caught(check_first_17_unchanged, set_cell(cur, 9, "S3_ntr", "9"), old)                          # мутант: ntr 2026 открытия, не вошедшего в таблицу
    assert caught(check_first_17_unchanged, set_cell(cur, 15, "S3_sharpe", "9"), old)                      # мутант: любая иная ячейка строки 2026
    assert caught(check_first_17_unchanged, set_cell(cur, 1, "S3_sharpe", "9"), old)                       # мутант: иная ячейка другой строки
    rows = K.read_csv_rows(R.CEL / K.NAME)
    n = len({r["num"] for r in rows})
    assert not caught(check_openings_three_periods, rows, n)
    assert caught(check_openings_three_periods, rows[:5] + rows[6:], n)                                    # мутант: у открытия два периода вместо трёх
    assert caught(check_openings_three_periods, rows[:3] + rows[3:6][::-1] + rows[6:], n)                  # мутант: периоды в другом порядке


def test_vorota_k_check_catches_changed_value_and_swapped_periods(tmp_path):
    (tmp_path / "m1").mkdir()
    (tmp_path / "m2").mkdir()
    bad = check_real(tmp_path / "m1", lambda t: t.replace(",2022_2026,", ",2022_2025,", 1))                  # мутант: период первой строки перепутан
    assert len(bad) == 1 and "в порядке периодов" in bad[0]
    lines = (R.CEL / K.NAME).read_text(encoding="utf-8").splitlines()
    col = K.HEAD.index("S3_ret_k")
    cells = lines[1].split(",")
    cells[col] = str(float(cells[col]) + 1.0)                                                              # мутант: доходность в год на 1 п.п. больше
    lines[1] = ",".join(cells)
    bad = check_real(tmp_path / "m2", lambda t: "\n".join(lines) + "\n")
    assert any("S3_ret_k" in b for b in bad)


# ───────────── таблица --svod ─────────────
def test_svod_table_width_short_mode_and_no_gate_bars(tmp_path):
    path = tmp_path / "CEL_SVOD.md"
    nums = SK.cmd_svod_k(path)
    text = path.read_text(encoding="utf-8")
    assert max(len(x) for x in SK.SV.fenced_lines(text)) <= SK.WIDTH and nums["best"] == SK.best_num_k(SK.by_num(K.read_csv_rows(R.CEL / K.NAME)))
    assert "17.28 / 15.59 %" in text and "открытие %d" % nums["best"] in text and "22-26" in text and "2026: 27 сессий" in text
    short = tmp_path / "short.md"
    SK.cmd_svod_k(short, krug=8, nomera="16-17")
    assert not short.exists()                                                                               # короткий режим файл не пишет
    with pytest.raises(SystemExit):
        SK.cmd_svod_k(short, krug=8)                                                                        # --krug без --nomera
    absent = max(int(r["num"]) for r in K.read_csv_rows(R.CEL / "vorota.csv")) + 1                          # номера, которого заведомо нет: последний + 1
    with pytest.raises(SystemExit):
        SK.cmd_svod_k(short, krug=8, nomera=f"17-{absent}")
    assert SK.parse_nomera("14-17") == {14, 15, 16, 17} and SK.parse_nomera("9") == {9}
    for mod in (K, KC, SK):
        src = Path(mod.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
        assert "D.gate" not in src and "build_market" not in src and "eval_pair" not in src and "read_bars" not in src


def test_open_block_width_on_extreme_values():
    def blk(v):
        r = {"num": "17", "n_ses": "1089", "years": "4.09"}
        r.update({f"{s}_{k}": v for s in K.STRATS for k in K.KEYS})
        r.update({"mera_pair_k": "1.871", "planka_k": "-1"})
        return r
    ks = {"2022_2026": blk("-100.123"), "2022_2025": blk("-100.123"), "2026": blk("-100.123")}
    lines = SK.open_block("17", ks, 1.871, -1)
    assert max(len(x) for x in lines) <= SK.WIDTH
    ks["2026"] = blk("")
    assert max(len(x) for x in SK.open_block("17", ks, 0.5, 0)) <= SK.WIDTH                                 # пустые значения — «-»

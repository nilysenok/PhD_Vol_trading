"""Лист H5: расчёт таблиц пакета на синтетике с известным ответом и мутанты (копия модуля во временном каталоге теста; в дереве мутантов нет)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17_extra
from models_v2.gl3v.xgbfix import h5_calc as C

SRC = Path(C.__file__)
TICKERS = [f"T{i:02d}" for i in range(17)]
# год -> (число дат, отношение r = rv / f); потеря q(r) = r − ln r − 1 одна на все строки года — M17 и D1 различимы (неравное число дат по годам)
YEARS = {2017: (5, 1.5), 2018: (2, 1.0), 2019: (3, 0.5), 2020: (2, 2.0), 2021: (2, 1.0), 2022: (2, 1.25), 2023: (2, 1.0), 2024: (2, 0.8), 2025: (2, 1.0)}


def q(r: float) -> float:
    return r - math.log(r) - 1.0


def make(yrs: dict = YEARS, tail: bool = True) -> tuple:
    """(кадры date, ticker, rv, f; таблица tp). Хвост: дата 2025-12-29 с датой цели в январе 2026 (отбрасывается строгим full), у неё r = 4."""
    fr, tp = [], []
    for y, (n, r) in yrs.items():
        ds = [pd.Timestamp(f"{y}-{1 + 2 * k:02d}-10") for k in range(n)]
        rr = [r] * n
        if y == 2025 and tail:
            ds.append(pd.Timestamp("2025-12-29")), rr.append(4.0)
        for d, x in zip(ds, rr):
            for t in TICKERS:
                fr.append((d, t, 1.0, 1.0 / x))
                tp.append((d, t, d + pd.Timedelta(days=7)))
    return pd.DataFrame(fr, columns=["date", "ticker", "rv", "f"]), pd.DataFrame(tp, columns=["date", "ticker", "tp5"])


def expected(yrs: dict, tail: bool) -> tuple:
    """(М17, D1) вручную: у всех бумаг одни и те же строки, поэтому М17 = средняя потеря по всем датам; D1 = среднее годовых средних."""
    pooled, tot, n_all = [], 0.0, 0
    for y, (n, r) in yrs.items():
        ls = [q(r)] * n + ([q(4.0)] if y == 2025 and tail else [])
        pooled.append(sum(ls) / len(ls))
        tot, n_all = tot + sum(ls), n_all + len(ls)
    return tot / n_all, float(np.mean(pooled))


def load_mut(tmp: Path, old: str, new: str):
    src = SRC.read_text(encoding="utf-8")
    assert old in src, f"мутант не отличается от честного пути: нет фрагмента {old!r}"
    p = tmp / "h5_calc_mut.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("h5_calc_mut", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prop_own(mod) -> bool:
    """Свойство: М17 и D1 full = известный ответ; D1 ≠ М17 (тест различает усреднения)."""
    df, tp = make()
    A = mod.variants([df], [df], tp)
    got = mod.own_metrics(mod.pair_L(A, A, "full"), mod.YEARS["full"])
    m, d1 = expected(YEARS, True)
    return abs(got["m17"] - m) < 1e-12 and abs(got["d1"] - d1) < 1e-12 and abs(m - d1) > 1e-3


def prop_strict(mod) -> bool:
    df, tp = make()
    A = mod.variants([df], [df], tp)
    full, strict = mod.pair_L(A, A, "full"), mod.pair_L(A, A, "full_strict")
    m, _ = expected(YEARS, False)
    return len(full) - len(strict) == 17 and abs(mod.own_metrics(strict, mod.YEARS["full_strict"])["m17"] - m) < 1e-12


def prop_windows(mod) -> bool:
    df, tp = make()
    A = mod.variants([df], [df], tp)
    n19 = len(mod.pair_L(A, A, "y2019"))
    L = mod.pair_L(A, A, "y2022_2025")
    return n19 == 3 * 17 and set(L["year"]) == {2022, 2023, 2024, 2025} and abs(mod.own_metrics(mod.pair_L(A, A, "y2019"), (2019,))["m17"] - q(0.5)) < 1e-12


def noisy(seed: int, shift: float) -> tuple:
    """Две серии на 60 датах: b — потеря q(r_t), a — потеря почти нулевая (f = rv·1,01·shift); a лучше b почти всегда, шум по датам есть (D_t не постоянна)."""
    rng = np.random.default_rng(seed)
    ds = pd.bdate_range("2018-01-02", periods=60)
    r = rng.uniform(0.5, 2.0, len(ds))
    rows_a, rows_b = [], []
    for d, x in zip(ds, r):
        for t in TICKERS:
            rows_a.append((d, t, 1.0, 1.0 / (1.01 * shift)))
            rows_b.append((d, t, 1.0, 1.0 / x))
    cols = ["date", "ticker", "rv", "f"]
    return pd.DataFrame(rows_a, columns=cols), pd.DataFrame(rows_b, columns=cols)


def prop_dm(mod) -> bool:
    a, b = noisy(1, 1.0)
    L = mod.core.pair_losses([a], [b], 5, "full")
    r = mod.dm_row(L, "full")
    rev = mod.dm_row(mod.core.pair_losses([b], [a], 5, "full"), "full")
    return (r["rel_pct"] < -50 and r["p1"] < 0.05 and abs(r["p_rev"] - (1 - r["p1"])) < 1e-12 and abs(r["p_two"] - 2 * min(r["p1"], r["p_rev"])) < 1e-12
            and rev["rel_pct"] > 50 and rev["p_rev"] < 0.05 and rev["p1"] > 0.95)


REG = [{"kind": "reg", "id": "X", "h": "5", "time": "2026-12-03T23:06:30", "code_sha": "s"}, {"kind": "res", "id": "X", "h": "5", "time": "2026-12-03T23:06:42", "code_sha": "s"}]


def prop_reg(mod) -> bool:
    """reg раньше res — да; res записана раньше reg (по позиции, время в порядке) — нет; по времени (позиция в порядке) — нет."""
    swapped_pos = [REG[1], REG[0]]
    late_reg = [dict(REG[0], time="2026-12-04T00:00:00"), REG[1]]
    return mod.reg_before_res(REG, "X")["ok"] and not mod.reg_before_res(swapped_pos, "X")["ok"] and not mod.reg_before_res(late_reg, "X")["ok"] and not mod.reg_before_res(REG[:1], "X")["ok"]


def prop_ext_sha(mod, tmp: Path) -> bool:
    """Расширенный sha меняется от правки `run.py` и `report.py`; прежний набор файлов (`S.CODE_FILES`) на него без них не влияет."""
    names = tuple(mod.S.CODE_FILES) + ("run.py", "report.py")
    base = tmp / "pkg"
    base.mkdir(exist_ok=True)
    for n in names:
        (base / n).write_text(f"# {n} v1\n")
    s0 = mod.ext_code_sha(base, mod.S.G)
    (base / "run.py").write_text("# run.py v2\n")
    s1 = mod.ext_code_sha(base, mod.S.G)
    (base / "report.py").write_text("# report.py v2\n")
    s2 = mod.ext_code_sha(base, mod.S.G)
    return s0 != s1 and s1 != s2


# ---- честный путь ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_own_metrics_known_answer_and_two_averagings_differ():
    assert prop_own(C)


def test_strict_full_drops_exactly_pairs_with_target_in_2026():
    assert prop_strict(C)


def test_windows_2019_and_2022_2025():
    assert prop_windows(C)


def test_rel_pct_negative_when_a_better():
    assert C.rel_pct(0.5, 1.0) == -50.0 and C.rel_pct(2.0, 1.0) == 100.0


def test_dm_row_one_sided_two_sided_and_sign():
    assert prop_dm(C)


def test_registry_order_by_position_and_time():
    assert prop_reg(C)


def test_ext_code_sha_covers_run_and_report(tmp_path):
    assert prop_ext_sha(C, tmp_path)


def test_num_comma_decimal():
    assert C.num("0,3793") == 0.3793 and C.num("") is None


# ---- мутанты: копия модуля во временном каталоге; каждый обязан быть пойман своим свойством ---------------------------------------------------------------------------------
def test_mutant_d1_replaced_by_m17_is_caught(tmp_path):
    m = load_mut(tmp_path, '"d1": float(evalq.d1(L, ["a"], tuple(ys))["a"])', '"d1": float(m17.m17(m17.per_ticker(L, ["a"], ys))["a"])')
    assert not prop_own(m)


def test_mutant_strict_uses_full_frames_is_caught(tmp_path):
    m = load_mut(tmp_path, 'core.pair_losses(fa["strict"], fb["strict"], H, "full")', 'core.pair_losses(fa["full"], fb["full"], H, "full")')
    assert not prop_strict(m)


def test_mutant_window_2022_2025_not_filtered_is_caught(tmp_path):
    m = load_mut(tmp_path, 'if w == "y2022_2025" else L', 'if False else L')
    assert not prop_windows(m)


def test_mutant_rel_pct_sign_flipped_is_caught(tmp_path):
    m = load_mut(tmp_path, "return 100.0 * (a / b - 1.0)", "return 100.0 * (1.0 - a / b)")
    assert not prop_dm(m)


def test_mutant_reverse_p_equals_p1_is_caught(tmp_path):
    m = load_mut(tmp_path, "pr = 1.0 - p1 if ok else None", "pr = p1 if ok else None")
    assert not prop_dm(m)


def test_mutant_registry_checks_time_only_is_caught(tmp_path):
    m = load_mut(tmp_path, 'bool(pr < ps and r0["time"] < r1["time"])', 'bool(r0["time"] < r1["time"])')
    assert not prop_reg(m)


def test_mutant_ext_sha_without_run_and_report_is_caught(tmp_path):
    m = load_mut(tmp_path, 'tuple(S.CODE_FILES) + ("run.py", "report.py"):', "tuple(S.CODE_FILES):")
    assert not prop_ext_sha(m, tmp_path)


# ---- замечания проверяющего (VERIFY_H5.md, п. 6.1 и 6.3): M4, M5 и M1, M2, M7 — на синтетике, без рядов проекта ------------------------------------------------------------------
def prop_p_two(mod) -> bool:
    """Двусторонний p = 2·min(p1, 1 − p1): известные значения; у пары «a лучше» (p1 мал) и у обратной (p1 > 0,95: 2·p1 > 1 не вероятность); пара и обратная дают один p."""
    a, b = noisy(1, 1.0)
    r = mod.dm_row(mod.core.pair_losses([a], [b], 5, "full"), "full")
    rev = mod.dm_row(mod.core.pair_losses([b], [a], 5, "full"), "full")
    known = abs(mod.p_two_sided(0.3) - 0.6) < 1e-12 and abs(mod.p_two_sided(0.8) - 0.4) < 1e-12 and mod.p_two_sided(0.5) == 1.0
    return (known and r["p1"] < 0.05 and abs(r["p_two"] - 2 * r["p1"]) < 1e-12 and rev["p1"] > 0.95 and 0.0 <= rev["p_two"] <= 1.0
            and abs(rev["p_two"] - 2 * rev["p_rev"]) < 1e-12 and abs(rev["p_two"] - r["p_two"]) < 1e-9)


def write_tseli(path: Path, target: str) -> Path:
    path.write_text(f'Модель,h,Цель\nXGBoost,h=5,"{target}"\nXGBoost,h=1,"0,5"\n', encoding="utf-8")
    return path


def prop_gate(mod) -> bool:
    """Ворота В2 = цель × 0,97 (буфер 3 %): при цели 0,93 (файл целей подменён `monkeypatch`) — 0,9021, а не 0,93; цель в таблице — сама цель; обе строки — из `gate_items`."""
    it = {k: v for k, v, _, _ in mod.gate_items()}
    return abs(it["цель full (TSELI_12.csv)"] - 0.93) < 1e-12 and abs(it["ворота: М17 full ≤"] - 0.9021) < 1e-12 and it["ворота: М17 full ≤"] < it["цель full (TSELI_12.csv)"]


def seed_frames(df: pd.DataFrame, ks=(1.0, 2.0)) -> list:
    """Зёрна: у зерна k прогноз f/k, то есть отношение rv/f = r·k (потеря q(r·k))."""
    return [df.assign(f=df["f"] / k) for k in ks]


def expected_seeds(ks=(1.0, 2.0)) -> float:
    """М17 full (хвост включён) вручную: потеря даты — среднее потерь зёрен q(r·k), у всех бумаг строки одни — М17 = среднее по датам."""
    ls = []
    for y, (n, r) in YEARS.items():
        ls += [sum(q(r * k) for k in ks) / len(ks)] * n + ([sum(q(4.0 * k) for k in ks) / len(ks)] if y == 2025 else [])
    return float(np.mean(ls))


def prop_seeds(mod) -> bool:
    """Зёрна усредняются в потерях: М17 двух зёрен = известный ответ и ≠ ответу по первому зерну (тест различает)."""
    df, tp = make()
    A = mod.variants(seed_frames(df), seed_frames(df), tp)
    got = mod.own_metrics(mod.pair_L(A, A, "full"), mod.YEARS["full"])["m17"]
    return abs(got - expected_seeds()) < 1e-12 and abs(expected_seeds() - expected_seeds((1.0,))) > 1e-3


def make_edge() -> tuple:
    """Две даты на границе строгого окна: 2025-12-24 с датой цели 2026-01-02 (строгое отбрасывает; r = 4) и 2025-12-29 с датой цели 2025-12-31 (строгое оставляет; r = 0,25)."""
    df, tp = make(tail=False)
    add_f, add_tp = [], []
    for d, x, t in ((pd.Timestamp("2025-12-24"), 4.0, pd.Timestamp("2026-01-02")), (pd.Timestamp("2025-12-29"), 0.25, pd.Timestamp("2025-12-31"))):
        add_f += [(d, tk, 1.0, 1.0 / x) for tk in TICKERS]
        add_tp += [(d, tk, t) for tk in TICKERS]
    return pd.concat([df, pd.DataFrame(add_f, columns=df.columns)], ignore_index=True), pd.concat([tp, pd.DataFrame(add_tp, columns=tp.columns)], ignore_index=True)


def prop_strict_edge(mod) -> bool:
    """Строгое full — по дате цели (≤ 31.12.2025), не по дате прогноза: 24.12 (цель 2026) уходит, 29.12 (цель 2025) остаётся."""
    df, tp = make_edge()
    A = mod.variants([df], [df], tp)
    strict, full = mod.pair_L(A, A, "full_strict"), mod.pair_L(A, A, "full")
    base = [q(r) for y, (n, r) in YEARS.items() for _ in range(n)]
    want = float(np.mean(base + [q(0.25)]))
    return (len(full) - len(strict) == 17 and abs(mod.own_metrics(strict, mod.YEARS["full_strict"])["m17"] - want) < 1e-12
            and sorted(set(strict["date"].dt.strftime("%m-%d")) & {"12-24", "12-29"}) == ["12-29"])


def dev_data() -> tuple:
    """Базовые годы + дата 2021-12-28 (r = 3) с датой цели 2022-01-04: по году прогноза она в dev, по дате цели — нет; ключи dev-панели (`m17_extra._KEYS`) строятся как в проекте — t⁺ ≤ 31.12.2021."""
    df, tp = make(tail=False)
    d = pd.Timestamp("2021-12-28")
    df = pd.concat([df, pd.DataFrame([(d, tk, 1.0, 1.0 / 3.0) for tk in TICKERS], columns=df.columns)], ignore_index=True)
    tp = pd.concat([tp, pd.DataFrame([(d, tk, pd.Timestamp("2022-01-04")) for tk in TICKERS], columns=tp.columns)], ignore_index=True)
    k = df.merge(tp, on=["date", "ticker"])
    k = k[(k["tp5"] <= pd.Timestamp("2021-12-31")) & (k["date"].dt.year >= 2017)]
    return df, tp, pd.MultiIndex.from_frame(k[["date", "ticker"]])


def prop_dev_by_target(mod) -> bool:
    """dev = дата цели ≤ 31.12.2021: пары 2021-12-28 в dev нет (число строк и М17 — известный ответ); по году прогноза она бы вошла."""
    df, tp, _ = dev_data()
    A = mod.variants([df], [df], tp)
    L = mod.pair_L(A, A, "dev")
    want = float(np.mean([q(r) for y, (n, r) in YEARS.items() if y <= 2021 for _ in range(n)]))
    return len(L) == 17 * sum(n for y, (n, _) in YEARS.items() if y <= 2021) and abs(mod.own_metrics(L, mod.YEARS["dev"])["m17"] - want) < 1e-12 and abs(q(3.0) - want) > 1e-3


def test_p_two_sided_known_answers_and_both_directions():
    assert prop_p_two(C)


def test_mutant_two_sided_p_equals_2_p1_is_caught(tmp_path):
    assert not prop_p_two(load_mut(tmp_path, "return 2.0 * min(p1, 1.0 - p1)", "return 2.0 * p1"))


def test_mutant_two_sided_p_max_instead_of_min_is_caught(tmp_path):
    assert not prop_p_two(load_mut(tmp_path, "return 2.0 * min(p1, 1.0 - p1)", "return 2.0 * max(p1, 1.0 - p1)"))


def test_gate_is_target_with_3pct_buffer(tmp_path, monkeypatch):
    monkeypatch.setattr(C.S, "TSELI", write_tseli(tmp_path / "TSELI_12.csv", "0,93"))
    assert prop_gate(C)


def test_mutant_gate_without_buffer_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(C.S, "TSELI", write_tseli(tmp_path / "TSELI_12.csv", "0,93"))
    m = load_mut(tmp_path, '("ворота: М17 full ≤", S.gate(), None, 0.0)', '("ворота: М17 full ≤", S.target(), None, 0.0)')
    assert not prop_gate(m)


def test_two_seeds_average_losses_known_answer():
    assert prop_seeds(C)


def test_mutant_first_seed_instead_of_mean_of_losses_is_caught(tmp_path):
    old = '    if w == "dev":\n        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")'
    m = load_mut(tmp_path, old, '    fa, fb = ({k: v[:1] for k, v in x.items()} for x in (fa, fb))\n' + old)
    assert not prop_seeds(m)


def test_strict_window_by_target_date_on_edge_dates():
    assert prop_strict_edge(C)


def test_mutant_strict_by_forecast_date_is_caught(tmp_path):
    m = load_mut(tmp_path, '"strict": LR.by_target(full, tp)[0]', '"strict": [f[f["date"] <= pd.Timestamp("2025-12-26")].reset_index(drop=True) for f in full]')
    assert not prop_strict_edge(m)


def test_dev_window_by_target_date(monkeypatch):
    monkeypatch.setitem(m17_extra._KEYS, 5, dev_data()[2])
    assert prop_dev_by_target(C)


def test_mutant_dev_by_forecast_year_is_caught(tmp_path, monkeypatch):
    monkeypatch.setitem(m17_extra._KEYS, 5, dev_data()[2])
    m = load_mut(tmp_path, '        return core.pair_losses(fa["dev"], fb["dev"], H, "dev")', '        return core.pair_losses(fa["full"], fb["full"], H, "full").query("year <= 2021").reset_index(drop=True)')
    assert not prop_dev_by_target(m)


# ---- ряды проекта (читает только сохранённые ряды; нет файлов — пропуск, не подмена) --------------------------------------------------------------------------------------
def test_real_xl6_k1_numbers_equal_resheniye():
    if not all(C.S.series_path("XL6", st, s).exists() for st in ("dev", "add") for s in C.S.SEEDS3):
        pytest.skip("рядов XL6 нет")
    A = C.variants(C.get("XL6K1", "dev"), C.get("XL6K1", "full"))
    assert abs(C.own_metrics(C.pair_L(A, A, "dev"), C.YEARS["dev"])["m17"] - 0.3793) < 5e-5
    assert abs(C.own_metrics(C.pair_L(A, A, "full"), C.YEARS["full"])["m17"] - 0.6228) < 5e-5
    assert len(C.pair_L(A, A, "full")) - len(C.pair_L(A, A, "full_strict")) == 85


def test_real_sha_table_keeps_symlinked_d1_paths_relative_to_root():
    """Ряды D1 в копии — символьные ссылки на другую копию: путь в таблице считается без `resolve` (иначе ValueError вне корня), sha — по содержимому."""
    d1 = [C.S.ROOT / f"data/regen/gl3v/U/T2S2/D1_h5_s{s}.parquet" for s in C.S.SEEDS3]
    if not all(p.exists() for p in d1):
        pytest.skip("рядов D1 нет")
    rows = [r for r in C.t_sha({})[1] if r["of"] == "D1"]
    assert [r["path"] for r in rows] == [f"data/regen/gl3v/U/T2S2/D1_h5_s{s}.parquet" for s in C.S.SEEDS3]
    assert all(r["status"] == "есть" and r["sha256"] == C.sha_file(p) for r, p in zip(rows, d1))

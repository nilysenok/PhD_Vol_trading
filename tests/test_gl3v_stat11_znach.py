"""Р8-STAT (Ж-324 п. 5, 8; (131)): значимость R11 — новое семейство (Холм m = 8 внутри), блочный бутстрап и MDE окна 2022–2025, стресс 2020, отчёт.

Известные ответы — на синтетике (17 бумаг); мутанты: окно 2022 включает 2021; Холм нового семейства вместе с основным; бутстрап без блоков; MDE при α, не равном объявленному.
Тесты на реальных файлах только читают (`R11_ZNACH.*`, снимок, источники R10).
"""
from __future__ import annotations

import copy
import csv
import io
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import stats as CS
from models_v2.gl3v.pow import mde as PM
from models_v2.gl3v.stat import boot, core
from models_v2.gl3v.stat import final_stat as FS
from models_v2.gl3v.stat import r10_oos as O
from models_v2.gl3v.stat import r11_calc as C
from models_v2.gl3v.stat import r11_known as K
from models_v2.gl3v.stat import r11_znach as R

TICKERS = [f"T{i:02d}" for i in range(17)]


def synth_pairs() -> pd.DataFrame:
    days = pd.bdate_range("2021-12-20", "2025-12-31")
    return pd.DataFrame([{"date": d, "ticker": t, "y": 1.0, "tp": days[i + 1]} for i, d in enumerate(days[:-1]) for t in TICKERS])


def synth_L(pairs: pd.DataFrame) -> pd.DataFrame:
    """a = 1 в окне 2022–2025 и 100 у пар с t⁺ в 2021 (попадут в окно — М17 сильно сдвинется); b = a + 0,1 + 0,2·k, k чередуется по датам."""
    L = pairs[["date", "ticker"]].copy()
    L["rv"] = 1.0
    L["year"] = L["date"].dt.year
    L["a"] = np.where(pairs["tp"] < pd.Timestamp("2022-01-01"), 100.0, 1.0)
    L["b"] = L["a"] + 0.1 + 0.2 * (L["date"].rank(method="dense").astype(int) % 2).to_numpy()
    return L


@pytest.fixture
def fast(monkeypatch):
    """Бутстрап коротким B (числа теста не зависят от B); боевая функция та же."""
    orig = C.boot_p
    monkeypatch.setattr(C, "boot_p", lambda L, h, **k: orig(L, h, B=199, **k))
    return orig


def run_eval(monkeypatch, keys_start=None):
    p = synth_pairs()
    L = synth_L(p)
    monkeypatch.setattr(core, "pair_losses", lambda *a, **k: L)
    monkeypatch.setattr(core, "require_years", lambda *a, **k: None)
    keys = O.oos_keys(p, keys_start)
    return R._eval({"family": "main", "h": "1", "hyp": "H1.4", "base": "b", "hybrid": "x"}, [], lambda: [], keys, 1, 9, False)  # noqa: SLF001


def test_eval_known_answer_window_2022_and_extras(monkeypatch, fast):
    r = run_eval(monkeypatch)
    assert r["data"] == "да" and r["m17_new"] == pytest.approx(1.0)
    assert r["T"] == len(set(synth_pairs()[synth_pairs()["tp"] >= pd.Timestamp("2022-01-01")]["date"]))
    assert 0 < r["p_boot"] < 0.05 and r["mde50_pct"] > 0 and r["mde80_pct"] > r["mde50_pct"] and r["mde80_holm_pct"] > r["mde80_pct"]
    assert r["stress_pct"] != r["stress_pct"]  # в синтетике нет дат 2020: Δ стресса не определена, а не 0


def test_mutation_window_2022_includes_2021_is_caught(monkeypatch, fast):
    honest = run_eval(monkeypatch)["m17_new"]
    mut = run_eval(monkeypatch, pd.Timestamp("2021-01-01"))["m17_new"]  # мутант: окно «2022» начинается в 2021
    assert honest == pytest.approx(1.0) and mut > 1.5 and mut != pytest.approx(honest)


def rows_for_adjust() -> list:
    def one(fam, p):
        return {"family": fam, "h": "1", "hyp": "x", "data": "да", "p1": p, "p_boot": p, "delta_pct": 1.0, "mde50_pct": 2.0, "mde80_pct": 3.0,
                "full": {"p1": p, "p_boot": p}}
    return [one("main", 0.001), one("main", 0.02)] + [one(R.NEW_FAM_KEY, p) for p in (0.004, 0.01, 0.2)]


def test_new_family_holm_m8_inside_family_only():
    rows = rows_for_adjust()
    R.adjust(rows)
    new = [r for r in rows if r["family"] == R.NEW_FAM_KEY]
    exp = CS.holm(np.asarray([0.004, 0.01, 0.2]), 8)
    assert [r["p_holm"] for r in new] == pytest.approx(list(exp)) and [r["full"]["p_holm"] for r in new] == pytest.approx(list(exp))
    assert [r["p_holm"] for r in rows[:2]] == pytest.approx(list(CS.holm(np.asarray([0.001, 0.02]), 9)))  # основное: m = 9, строки нового семейства не входят
    alone = [r for r in rows_for_adjust() if r["family"] == "main"]
    R.adjust(alone)
    assert [r["p_holm"] for r in alone] == pytest.approx([r["p_holm"] for r in rows[:2]])


def test_mutation_new_family_holm_together_with_main_is_caught(monkeypatch):
    rows = rows_for_adjust()
    R.adjust(rows)
    honest = [r["p_holm"] for r in rows if r["family"] == R.NEW_FAM_KEY]
    with pytest.raises(ValueError):
        C.holm_new([0.1] * 9)  # честная функция отказывает на 9 гипотезах при объявленных 8
    monkeypatch.setattr(C, "holm_new", lambda p: CS.holm(np.asarray(p, dtype=float), 17))  # мутант: m = 9 + 8
    mut_rows = rows_for_adjust()
    R.adjust(mut_rows)
    mut = [r["p_holm"] for r in mut_rows if r["family"] == R.NEW_FAM_KEY]
    assert mut != pytest.approx(honest) and mut[0] == pytest.approx(min(1.0, 17 * 0.004))


def test_boot_block_by_horizon_and_mutation_without_blocks_is_caught(monkeypatch):
    L = K.synth_L()
    seen = []
    orig = boot.stationary_indices
    monkeypatch.setattr(boot, "stationary_indices", lambda T, block, B, rng: (seen.append(block), orig(T, block, B, rng))[1])
    honest = {h: C.boot_p(L, h, B=199) for h in (1, 5, 22)}
    assert sorted(set(seen)) == [22, 44] and seen[0] == 22 and seen[-1] == 44  # h1, h5 — 22; h22 — 44
    assert C.boot_p(L, 1, B=199) == honest[1]  # воспроизводимо по seed
    monkeypatch.setattr(C, "boot_block", lambda h: 1)  # мутант: бутстрап без блоков
    assert C.boot_p(L, 1, B=199) != pytest.approx(honest[1], abs=0.02) and C.boot_p(L, 1, B=199) < honest[1]


def test_boot_p_equals_final_stat_p_boot_at_same_block_and_seed():
    L = K.synth_L(T=300)
    assert C.boot_p(L, 5, B=499) == FS.boot_p_ci(L, 5, 499)["p_boot"]


def test_mde_equals_pow_at_alpha_010_and_grows_with_smaller_alpha():
    L = K.synth_L(T=500)
    D = core.d_series(L)
    x, dates = D.to_numpy() * len(D), D.index.to_numpy()
    for h in (1, 5, 22):
        ref, mine = PM.analyse(x, dates, h, "r1"), C.mde_alpha(x, dates, h, 0.10)
        assert mine["mde50"] == pytest.approx(ref["mde50"], rel=1e-14) and mine["mde80"] == pytest.approx(ref["mde80"], rel=1e-14)
    assert C.mde_alpha(x, dates, 1, 0.05)["mde50"] > C.mde_alpha(x, dates, 1, 0.10)["mde50"]
    base = 2.0
    pc = C.mde_pct(L, 1, base, m=9)
    assert pc["mde50_pct"] == pytest.approx(100 * C.mde_alpha(x, dates, 1, C.ALPHA)["mde50"] / base) and pc["mde80_holm_pct"] > pc["mde80_pct"] > pc["mde50_pct"]


def test_mutation_mde_alpha_wrong_is_caught(monkeypatch):
    L = K.synth_L(T=500)
    honest = C.mde_pct(L, 1, 1.0, 9)["mde50_pct"]
    monkeypatch.setattr(C, "ALPHA", 0.10)
    mut = C.mde_pct(L, 1, 1.0, 9, alpha=C.ALPHA)["mde50_pct"]
    assert mut < honest  # объявленный α = 0,05: мутант с 0,10 занижает MDE


def test_power_note_and_below_mde_known_answers():
    assert C.below_mde(0.5, 1.0) and not C.below_mde(1.0, 1.0) and not C.below_mde(-0.5, 1.0) and not C.below_mde(float("nan"), 1.0)
    assert "недостаток мощности" in C.power_note(0.5, 1.0, 2.0, 0.3)
    assert "Δ ≤ 0" in C.power_note(-3.0, 1.0, 2.0, 0.9)
    assert C.power_note(5.0, 1.0, 2.0, 0.01) == "значимо на окне"


def test_stress_delta_known_answer_uses_only_dates_2020_02_to_04():
    days = pd.bdate_range("2020-01-02", "2020-06-30")
    L = pd.DataFrame([{"date": d, "ticker": t, "year": 2020, "a": 1.0 if pd.Timestamp("2020-02-01") <= d <= pd.Timestamp("2020-04-30") else 9.0,
                       "b": 2.0 if pd.Timestamp("2020-02-01") <= d <= pd.Timestamp("2020-04-30") else 3.0} for d in days for t in TICKERS])
    assert C.stress_delta(L) == pytest.approx(50.0)  # 100·(1 − 1/2); вне отрезка потери другие — не входят
    assert C.stress_delta(L[L["ticker"] != "T00"]) != C.stress_delta(L)  # не 17 бумаг — NaN, а не число
    assert C.stress_delta(L[L["date"] > pd.Timestamp("2020-05-01")]) != C.stress_delta(L)


def test_known_answers_cli_function_is_green():
    assert K.failures() == []


# ---- реальные выходы (только чтение) ----

def load_csv(rel):
    return list(csv.reader(io.StringIO((R.ROOT / rel).read_text(encoding="utf-8"))))


HOLM_COLS = {11, 12, 19}  # p Холма, p бутстрапа с Холмом, p Холма 2022–2025: семейство общее для всех h, меняется при любом сдвиге p другого канала (R11: h1 — HGT)
HYB_COLS = {4, 6, 8, 9, 10, 15, 17, 18}  # канал, М17 гибрида, Δ, DM, p и их окно 2022–2025: у строки с заменённым каналом законно другие


def hybrid_id(h: int, arch: bool) -> str:
    p = R.ROOT / "docs/otchety/gl3v/FIX" / ("arhiv/FIX_h%d_e7419cd2.json" % h if arch else "FIX_h%d.json" % h)  # архив R10 — своего выпуска; живой — R11
    return json.loads(p.read_text(encoding="utf-8"))["hybrid"]["id"]


def manifest_ids(h: int, arch: bool) -> set:
    """Все series_id версий из манифеста: архив R10 или живой."""
    p = R.ROOT / "docs/otchety/gl3v/FIX" / ("arhiv/FIX_h%d_e7419cd2.json" % h if arch else "FIX_h%d.json" % h)
    return {v["series_id"] for v in json.loads(p.read_text(encoding="utf-8"))["versions"]}


def base_id(cell: str) -> str:
    """id версии в ячейке базы вида «Модель: id (KL…)»; у ячеек без id — вся ячейка."""
    return cell.split(": ", 1)[1].split(" (", 1)[0] if ": " in cell else cell


def r10_rows_problems(a: list, b: list, old: dict, new: dict) -> list:
    """Строки R10 в таблице R11. Канал горизонта в R11 заменён (`old[h]` → `new[h]`) — у такой строки законно другие столбцы гибрида, остальные (база, окно, m, статус) — прежние;
    у строк с прежним каналом все столбцы прежние, кроме p Холма: семейство общее, и замена канала h1 сдвигает порядок p."""
    bad = [] if a[0] == b[0][:len(a[0])] and len(b) > len(a) else ["шапка или число строк"]
    for ra, rb in zip(a[1:], b[1:len(a)]):
        h = int(ra[1])
        if ra[4] != old[h] or rb[4] != new[h]:
            bad.append(f"канал строки {ra[:4]}: {ra[4]} → {rb[4]}, ожидалось {old[h]} → {new[h]}")
            continue
        if ra[5] != rb[5]:  # база заменена после R10: прежний id — в архиве R10, новый — в живом манифесте (id из манифестов); остальные столбцы законно другие
            if ra[:4] != rb[:4] or base_id(ra[5]) not in manifest_ids(h, True) or base_id(rb[5]) not in manifest_ids(h, False) or base_id(ra[5]) == base_id(rb[5]):
                bad.append(f"{ra[:4]} база {ra[5]} → {rb[5]}: замена не подтверждена манифестами")
            continue
        skip = HOLM_COLS | (HYB_COLS if old[h] != new[h] else set())
        bad += [f"{ra[:4]} столбец {j}: {ra[j]} ≠ {rb[j]}" for j in range(len(ra)) if j not in skip and ra[j] != rb[j]]
    return bad


def test_real_r10_rows_unchanged_in_r11():
    """Столбцы R10 в `R11_ZNACH.csv` совпадают с `R10_ZNACH.csv` (одно определение), кроме канала h1 (в R11 заменён — id из манифестов: архив R10 и живой) и p Холма (общее семейство)."""
    a, b = load_csv("docs/otchety/gl3v/STAT/R10_ZNACH.csv"), load_csv(R.OUT_CSV)
    old, new = {h: hybrid_id(h, True) for h in (1, 5, 22)}, {h: hybrid_id(h, False) for h in (1, 5, 22)}
    assert old[1] != new[1] and old[5] == new[5] and old[22] == new[22], (old, new)  # R11: заменён только канал h1
    assert r10_rows_problems(a, b, old, new) == []


def test_r10_rows_check_catches_mutants():
    a, b = load_csv("docs/otchety/gl3v/STAT/R10_ZNACH.csv"), load_csv(R.OUT_CSV)
    old, new = {h: hybrid_id(h, True) for h in (1, 5, 22)}, {h: hybrid_id(h, False) for h in (1, 5, 22)}
    i = next(k for k, r in enumerate(b[1:len(a)], 1) if r[1] == "5")  # строка с прежним каналом: подменённый Δ
    m = copy.deepcopy(b)
    m[i][8] = "9,999"
    assert r10_rows_problems(a, m, old, new)
    j = next(k for k, r in enumerate(b[1:len(a)], 1) if r[1] == "1")  # строка с новым каналом: подменённая база
    m = copy.deepcopy(b)
    m[j][7] = "9,999"
    assert r10_rows_problems(a, m, old, new)
    m = copy.deepcopy(b)
    m[j][4] = old[1]  # канал h1 не заменён
    assert r10_rows_problems(a, m, old, new)


def test_real_new_family_has_declared_eight_and_kl_from_table_a():
    inp = json.loads((R.ROOT / R.SNAP).read_text(encoding="utf-8"))
    new = [r for r in inp["OOS"]["rows"] if r["family"] == R.NEW_FAM_KEY]
    assert {(r["h"], r["hyp"]) for r in new} == {("1", "S.GRU"), ("1", "S.LSTM"), ("5", "S.GRU"), ("5", "S.LSTM"), ("5", "S.HARC"), ("22", "S.GRU"), ("22", "S.LSTM"), ("22", "S.HARC")}
    assert all(r["data"] == "да" for r in new)
    kal = R.kal_rows(R.ROOT)
    for r in new:
        if r["hyp"] in ("S.GRU", "S.LSTM"):
            name = r["hyp"][2:]
            assert r["base"].endswith(f"({kal[(name, int(r['h']))]['selected']})")
    assert [r["full"]["p_holm"] for r in new] == pytest.approx(list(C.holm_new([r["full"]["p1"] for r in new])))  # порядок строк = порядок p
    assert [r["p_holm"] for r in new] == pytest.approx(list(C.holm_new([r["p1"] for r in new])))


def test_real_hybrid_in_new_family_is_same_series_as_main_rows():
    inp = json.loads((R.ROOT / R.SNAP).read_text(encoding="utf-8"))
    assert R.consistency(inp, inp["OOS"]["rows"]) == []
    bad = copy.deepcopy(inp["OOS"]["rows"])
    nr = next(r for r in bad if r["family"] == R.NEW_FAM_KEY)
    nr["m17_full_new"] += 1e-3  # мутант: гибрид нового семейства — не тот ряд
    assert R.consistency(inp, bad)
    assert R.consistency(inp, [r for r in inp["OOS"]["rows"] if not (r["family"] == R.NEW_FAM_KEY and r["hyp"] == "S.GRU")])  # восемь гипотез объявлены


def test_real_check_catches_edits_in_tmp_root(tmp_path):
    for rel in (R.SNAP, R.OUT_MD, R.OUT_CSV):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(R.ROOT / rel, tmp_path / rel)
    assert R.cmd_check(tmp_path) == 0
    p = tmp_path / R.OUT_CSV
    good = p.read_text(encoding="utf-8")
    p.write_text(good + "full,1\n", encoding="utf-8")
    assert R.cmd_check(tmp_path) == 1
    p.write_text(good, encoding="utf-8")
    s = tmp_path / R.SNAP
    d = json.loads(s.read_text(encoding="utf-8"))
    d["OOS"]["rows"][0]["p1"] = 0.5  # число окна подменено при нетронутом sha
    s.write_text(json.dumps(d, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    assert R.cmd_check(tmp_path) == 1


def test_cli_unknown_flag_refuses_without_write(capsys):
    assert R.main(["--help"]) == 2 and R.main([]) == 2 and R.main(["--write", "--check"]) == 2

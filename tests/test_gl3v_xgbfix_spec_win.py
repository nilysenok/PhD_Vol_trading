"""Лист С, правки по замечаниям проверяющего (04.12): окно года — год ДАТЫ ПРОГНОЗА (мутант «год даты цели» в `dm_row` и в табличной части ловится синтетикой на стыке лет, h = 5 и 22);
панель t⁺ режется при чтении; сводка «против какой HAR-J» и цели из документа; С1: best_params.json, сканер чтений, C09 «не пересчитано».
Мутант — копия модуля во временном каталоге теста; фрагмент не найден — тест падает."""
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.xgbfix import spec_calc as C, spec_md, spec_orig, spec_run, spec_series as SS, spec_tables as ST

SRC = Path(C.__file__).parent
_D = pd.bdate_range("2018-12-03", "2020-01-31")  # стык 2018/2019 и 2019/2020
DAYS = _D[~((_D >= "2019-12-24") & (_D <= "2019-12-31"))]  # дыра в конце 2019: сдвиг «год цели» не уравновешивается симметрично с началом года
N18, N19, N20 = (int((DAYS.year == y).sum()) for y in (2018, 2019, 2020))
DIR = ROOT / "docs/plany/xgb/spec"


def load_mutant(tmp_path, name, old, new, abs_imports=False):
    """Копия модуля `name` с заменой `old` -> `new` (ровно одно вхождение), иначе тест падает."""
    src = (SRC / f"{name}.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"мутант {name}: «{old[:60]}» встречается {src.count(old)} раз"
    src = src.replace(old, new)
    if abs_imports:
        src = src.replace("from . import", "from models_v2.gl3v.xgbfix import")
    tag = abs(hash((old, new)))  # уникальное имя файла: иначе мутанты одного размера в одну секунду берут чужой .pyc
    (tmp_path / "mut").mkdir(exist_ok=True)
    p = tmp_path / "mut" / f"{name}_mut_{tag}.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{name}_win_mut_{tag}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def frames(slope):
    rows = [(d, f"T{k:02d}", 1.0, 1.0 / (1 + slope * (1.0 + 0.3 * math.sin(j + k)))) for k in range(17) for j, d in enumerate(DAYS)]
    return pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])


def tp_table(h):
    t = pd.DataFrame([(d, f"T{k:02d}") for k in range(17) for d in DAYS], columns=["date", "ticker"])
    t["tp"] = t.groupby("ticker", sort=False)["date"].shift(-h)  # дата h-й следующей строки бумаги; у последних h строк — NaT
    return t


def indep_m17(fa, year):
    d = fa[fa["date"].dt.year == year]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["ticker"]).mean().mean())


def win_checks(M, h) -> list:
    """Известный ответ окна года на стыке лет: годом строки служит год ДАТЫ ПРОГНОЗА. Пусто — модуль честный; иначе названы функции с ошибкой окна."""
    fa, fb, bad = frames(0.05), frames(0.20), []

    def ck(tag, fn):
        try:
            msg = fn()
        except Exception as e:  # мутант может падать — это тоже не честный модуль
            msg = f"исключение {type(e).__name__}"
        if msg:
            bad.append(f"{tag}: {msg}")
    L = M.attach_tp(M.own_L([fa]), tp_table(h), h)
    ck("year_table", lambda: None if M.year_table(L).set_index("year")["n_rows"].to_dict() == {2018: 17 * N18, 2019: 17 * N19, 2020: 17 * N20} else "строки по годам")
    ck("totals", lambda: None if (lambda t: t["n_rows"] == 17 * N19 and abs(t["M17"] - indep_m17(fa, 2019)) < 1e-12)(M.totals(L, (2019,))) else "строки или М17 2019")
    d19 = fa[fa["date"].dt.year == 2019]
    q19 = ((d19["rv"] / d19["f"]) - np.log(d19["rv"] / d19["f"]) - 1).groupby(d19["ticker"]).mean()
    ck("ticker_table", lambda: None if (lambda t: (t["n_rows"] == N19).all() and np.allclose(t["q"], q19.reindex(t.index), rtol=0, atol=1e-12))(M.ticker_table(L, (2019,))) else "строки и потери бумаг 2019")
    ck("dm_row", lambda: None if (lambda d: d["n_rows"] == 17 * N19 and d["T"] == N19 and abs(d["m17_x"] - indep_m17(fa, 2019)) < 1e-12
                                  and abs(d["m17_base"] - indep_m17(fb, 2019)) < 1e-12)(M.dm_row(M.pair_L([fa], [fb]), h, (2019,))) else "строки, дат и М17 2019")
    return bad


@pytest.mark.parametrize("h", [5, 22])
def test_honest_window_is_year_of_forecast_date(h):
    assert win_checks(C, h) == []


WIN_MUTANTS = [
    ("dm_row_by_target_year", 'Lw = L[L["year"].isin(list(years))].reset_index(drop=True)', 'Lw = L[(L["date"] + pd.offsets.BDay(h)).dt.year.isin(list(years))].reset_index(drop=True)', "dm_row"),
    ("totals_by_target_year", '    return {"n_rows": int(L["year"].isin(list(years)).sum()), "D1"', '    L = L.assign(year=L["tp"].dt.year)\n    return {"n_rows": int(L["year"].isin(list(years)).sum()), "D1"', "totals"),
    ("year_table_by_target_year", "    pool = evalq.by_year(L, [col])[col]", '    L = L.assign(year=L["tp"].dt.year)\n    pool = evalq.by_year(L, [col])[col]', "year_table"),
    ("ticker_table_by_target_year", '    sub = L[L["year"].isin(list(years))]', '    L = L.assign(year=L["tp"].dt.year)\n    sub = L[L["year"].isin(list(years))]', "ticker_table"),
]


@pytest.mark.parametrize("h", [5, 22])
@pytest.mark.parametrize("name,old,new,tag", WIN_MUTANTS, ids=[m[0] for m in WIN_MUTANTS])
def test_window_by_target_year_mutant_is_caught(tmp_path, name, old, new, tag, h):
    got = win_checks(load_mutant(tmp_path, "spec_calc", old, new), h)
    assert any(m.startswith(tag) for m in got), f"мутант {name} (h={h}) не пойман: {got}"


def test_attach_tp_nat_only_for_last_h_rows_with_h_given():
    fa = frames(0.05)
    L = C.own_L([fa])
    ok = C.attach_tp(L, tp_table(5), 5)
    assert int(ok["tp"].isna().sum()) == 17 * 5 and C.strict(ok)["tp"].notna().all()  # NaT — t⁺ после обрезки: из строгого full выпадают
    with pytest.raises(ValueError):
        C.attach_tp(L, tp_table(5))  # h не задан — пустое t⁺ недопустимо
    with pytest.raises(ValueError):
        C.attach_tp(L, tp_table(22), 5)  # пустых t⁺ у бумаги больше h
    with pytest.raises(ValueError):
        C.attach_tp(L, tp_table(5).iloc[10:], 5)  # строк нет в панели


def _features(tmp_path):
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-29", "2025-12-30", "2026-01-05", "2026-02-03", "2025-12-30"]), "ticker": ["AFLT"] * 4 + ["ZZZZ"]})
    d["date"] = d["date"].dt.date
    p = tmp_path / "features.parquet"
    d.to_parquet(p)
    return p


def test_tp_of_cuts_panel_at_read_and_mutant_without_cut_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(SS, "FEATURES", _features(tmp_path))
    t = SS.tp_of(1)
    assert list(t["ticker"].unique()) == ["AFLT"] and list(t["date"].dt.strftime("%Y-%m-%d")) == ["2025-12-29", "2025-12-30"]  # 2026 и чужая бумага не материализуются
    assert t["tp"].iloc[0] == pd.Timestamp("2025-12-30") and pd.isna(t["tp"].iloc[1])  # t⁺ строки 30.12 — в 2026: после обрезки пусто
    m = load_mutant(tmp_path, "spec_series", 'P = pd.read_parquet(FEATURES, columns=["date", "ticker"], filters=[("date", "<=", LAST_DATE)])', 'P = pd.read_parquet(FEATURES, columns=["date", "ticker"])')
    m.FEATURES = SS.FEATURES
    assert m.tp_of(1)["date"].max() > pd.Timestamp("2025-12-31"), "мутант без обрезки читает 2026 — тест обрезки не слепой"


def test_tp_of_real_panel_equals_full_panel_where_defined_and_nat_after_cut():
    P = data.load("full")
    for h in (1, 5, 22):
        old = P[P["date"] <= pd.Timestamp("2025-12-31")][["date", "ticker", f"tp{h}"]].rename(columns={f"tp{h}": "tp"})
        new = SS.tp_of(h)
        m = old.merge(new, on=["date", "ticker"], suffixes=("_old", ""), validate="one_to_one")
        assert len(m) == len(old) == len(new) and new["date"].max() <= pd.Timestamp("2025-12-31")
        exp = m["tp_old"].where(m["tp_old"] <= pd.Timestamp("2025-12-31"))
        assert (m["tp"].fillna(pd.Timestamp("1900-01-01")) == exp.fillna(pd.Timestamp("1900-01-01"))).all()
        assert int(new["tp"].isna().sum()) == 17 * h


# ---- сводка «против какой HAR-J» (S5) -------------------------------------------------------------------------------------------------------------

DM_ROWS = {  # (spec, h, base): (rel_pct, p_one, p_two); у «orig h22 simple» ряда нет
    ("orig", 1, "exact"): (7.864, 0.999923, 0.000155), ("orig", 1, "simple"): (8.853, 0.999436, 0.001127), ("orig", 1, "print"): (-22.975, 0.000211, 0.000422),
    ("orig", 5, "exact"): (45.043, 0.957593, 0.084815), ("orig", 5, "simple"): (45.274, 0.95039, 0.09922), ("orig", 5, "print"): (18.783, 0.908914, 0.182172),
    ("orig", 22, "exact"): (20.602, 0.870695, 0.258609), ("orig", 22, "simple"): None, ("orig", 22, "print"): (16.223, 0.831594, 0.336813),
    ("cur", 1, "exact"): (-1.365, 0.133223, 0.266445), ("cur", 1, "simple"): (-0.46, 0.384582, 0.769164), ("cur", 1, "print"): (-29.565, 0.000021, 0.000042),
    ("cur", 5, "exact"): (-1.676, 0.176289, 0.352578), ("cur", 5, "simple"): (-1.519, 0.050223, 0.100446), ("cur", 5, "print"): (-19.478, 0.017384, 0.034767),
    ("cur", 22, "exact"): (17.832, 0.865126, 0.269748), ("cur", 22, "simple"): None, ("cur", 22, "print"): (13.553, 0.818488, 0.363024),
}


def synth_dm():
    rows = []
    for (k, h, b), v in DM_ROWS.items():
        for w in ("full", "2022-2025", "2019"):  # в окнах кроме full — «чужие» числа: выбор окна проверяется
            x = v if (w == "full" and v) else ((1.0 + 7 * h, 0.5, 0.5) if v else None)
            rows.append({"spec": k, "spec_id": f"{k}_id", "h": h, "base": b, "base_id": f"{b}{h}", "window": w, "status": "ок" if x else "нет роли simple", "n_rows": 100.0 if x else np.nan,
                         "m17_x": 1.0 if x else np.nan, "m17_base": 1.0 if x else np.nan, "rel_pct": x[0] if x else np.nan, "p_one": x[1] if x else np.nan, "p_two": x[2] if x else np.nan})
    return pd.DataFrame(rows)


DOC = "# Цели\n\n**Бустинги против HAR-J (отрицательное значение — бустинг лучше):**\n\n| Модель | h1 | h5 | h22 |\n|---|---|---|---|\n| XGBoost | −18,7% | +25,7% | +22,2% |\n| LightGBM | −22,9% | +8,1% | −5,6% |\n"


def test_targets_vs_harj_known_answer_and_mutants(tmp_path, monkeypatch):
    doc = tmp_path / "doc.md"
    doc.write_text("| XGBoost | −1,0% | +2,0% | +3,0% |\n\n" + DOC, encoding="utf-8")  # строка XGBoost ДО заголовка — не берётся
    monkeypatch.setattr(ST, "DOC_T", doc)
    t, src = ST.targets_vs_harj()
    assert t == {1: -18.7, 5: 25.7, 22: 22.2} and src.endswith("doc.md:9")
    for old, new in (('.replace("−", "-")', '.replace("−", "")'), ('.replace("%", "").replace(",", ".")', '.replace("%", "")')):
        m = load_mutant(tmp_path, "spec_tables", old, new, abs_imports=True)
        m.DOC_T = doc
        try:
            got = m.targets_vs_harj()[0]
        except ValueError:
            got = None
        assert got != {1: -18.7, 5: 25.7, 22: 22.2}, f"мутант {old} не пойман"


def test_protiv_harj_known_answer_window_full_and_mutants(tmp_path):
    S5 = ST.protiv_harj(synth_dm(), {1: -18.7, 5: 25.7, 22: 22.2}, "doc:8")
    assert len(S5) == 6 and set(S5["spec"]) == {"orig", "cur"}
    r = S5[(S5["spec"] == "orig") & (S5["h"] == 1)].iloc[0]
    assert (r["print_rel_pct"], r["print_p_one"], r["print_p_two"], r["exact_rel_pct"], r["target_pct"]) == (-22.975, 0.000211, 0.000422, 7.864, -18.7)
    assert S5[(S5["spec"] == "cur") & (S5["h"] == 22)].iloc[0]["simple_status"] == "нет роли simple" and S5[(S5["spec"] == "cur") & (S5["h"] == 22)].iloc[0]["target_pct"] == 22.2
    m = load_mutant(tmp_path, "spec_tables", 'f"{b}_p_one": x["p_one"], f"{b}_p_two": x["p_two"]', 'f"{b}_p_one": x["p_two"], f"{b}_p_two": x["p_one"]', abs_imports=True)
    assert m.protiv_harj(synth_dm(), {1: 0, 5: 0, 22: 0}, "").iloc[0]["exact_p_one"] != S5.iloc[0]["exact_p_one"], "мутант «p_one ↔ p_two» не пойман"
    m = load_mutant(tmp_path, "spec_tables", '(dm["window"] == "full")]', '(dm["window"] == "2019")]', abs_imports=True)
    assert m.protiv_harj(synth_dm(), {1: 0, 5: 0, 22: 0}, "").iloc[0]["exact_rel_pct"] != S5.iloc[0]["exact_rel_pct"], "мутант «окно не full» не пойман"


def md_known(M) -> list:
    S5 = ST.protiv_harj(synth_dm(), {1: -18.7, 5: 25.7, 22: 22.2}, "doc:8")
    s, bad = M.protiv_block({"S5_PROTIV_HARJ": S5}), []
    note = s.strip().splitlines()[-1]
    if not ("печатной HAR-J диссертации -22,98 % (p одност. 0,0002)" in note and "точной R14 +7,86 % (p одност. 0,9999)" in note and note.count("h1") == 1):
        bad.append("нейтральная строка: знак зависит от базы (h1 исходной)")
    if "h5" in note or "h22" in note or "текущая" in note:
        bad.append("нейтральная строка: только там, где знак различается")
    if "| +7,86 % | 0,9999 | 0,0002 |" not in s or "| -22,98 % | 0,0002 | 0,0004 | -18,7 % |" not in s:
        bad.append("ячейки: разница, p одност., p двуст., по целям")
    if any(w in s for w in ("лучше/хуже", "значимо", "хуже HAR", "лучше HAR")):
        bad.append("оценочные слова")
    return bad


def test_md_protiv_block_known_answer_neutral_and_mutants(tmp_path):
    assert md_known(spec_md) == []
    m = load_mutant(tmp_path, "spec_md", "len({np.sign(x[1]) for x in av}) > 1", "len({np.sign(x[1]) for x in av}) > 2", abs_imports=True)
    assert "нейтральная строка: знак зависит от базы (h1 исходной)" in md_known(m)
    m = load_mutant(tmp_path, "spec_md", 'pv(getattr(r, f"{b}_p_one")), pv(getattr(r, f"{b}_p_two"))]', 'pv(getattr(r, f"{b}_p_two")), pv(getattr(r, f"{b}_p_one"))]', abs_imports=True)
    assert "ячейки: разница, p одност., p двуст., по целям" in md_known(m)


def test_real_s5_equals_s3_and_targets_come_from_document():
    T = spec_run.read_tables()
    S5, DM = T["S5_PROTIV_HARJ"], T["S3_DM"]
    assert len(S5) == 6
    for r in S5.itertuples():
        for b in ("exact", "simple", "print"):
            x = DM[(DM["spec"] == r.spec) & (DM["h"] == r.h) & (DM["base"] == b) & (DM["window"] == "full")].iloc[0]
            for c in ("rel_pct", "p_one", "p_two"):
                assert np.isclose(getattr(r, f"{b}_{c}"), x[c], rtol=1e-12, atol=0, equal_nan=True)
    doc = (ROOT / "docs/plany/Целевые_значения_глава3.md").read_text(encoding="utf-8")
    tail = doc[doc.index("**Бустинги против HAR-J"):]
    nums = [float(x.replace("−", "-").replace(",", ".")) for x in re.search(r"\| XGBoost \| (\S+)% \| (\S+)% \| (\S+)% \|", tail).groups()]
    assert [float(S5[S5["h"] == h]["target_pct"].iloc[0]) for h in (1, 5, 22)] == nums == [-18.7, 25.7, 22.2]
    md = (DIR / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8")
    assert "### 3.3 Сводка: против какой HAR-J" in md and "## Против какой HAR-J" in (DIR / "KLYUCH_CHISLA.md").read_text(encoding="utf-8")


# ---- С1: best_params.json, сканер чтений, C09 ------------------------------------------------------------------------------------------------

DOCX = {"max_depth": (3, 8), "n_estimators": (500, 2000), "learning_rate": (0.01, 0.1), "subsample": (0.7, 0.9), "colsample_bytree": (0.5, 0.8),
        "min_child_weight": (5, 50), "reg_alpha": (0.0, 1.0), "reg_lambda": (0.0, 5.0)}  # таблица 2.6 (docx), столбец XGBoost


def test_best_params_out_of_docx_independent_count_is_8_of_24():
    g = spec_run.read_tables()["S1_GIPERPARAMETRY"]
    out = 0
    for h in (1, 5, 22):
        b = json.load(open(ROOT / f"moex_volatility/models/xgboost/h{h}/best_params.json"))
        for k, (lo, hi) in DOCX.items():
            ok = lo <= b[k] <= hi
            assert g.query("h == @h and parameter == @k").iloc[0]["best_in_docx"] == ("да" if ok else "нет")
            out += not ok
    assert out == 8


def test_scan_best_params_known_answer_and_mutants(tmp_path):
    mut_dir, tmp_path = tmp_path, tmp_path / "tree"  # мутанты — в tmp/mut, сканируется только tmp/tree
    tmp_path.mkdir()
    (tmp_path / "a.py").write_text("x = 1\nwith open(p / 'best_params.json', 'w') as f:\n    pass\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import json\nb = json.load(open('h1/best_params.json'))\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("p = f'{stage}_best_params.json'\n", encoding="utf-8")  # другой файл
    (tmp_path / "skip").mkdir()
    (tmp_path / "skip" / "d.py").write_text("open('best_params.json')\n", encoding="utf-8")
    wr, rd = spec_orig.best_params_refs((tmp_path,), ("/skip",))
    assert [w.rsplit("/", 1)[1] for w in wr] == ["a.py:2"] and [r.rsplit("/", 1)[1] for r in rd] == ["b.py:2"]
    m = load_mutant(mut_dir, "spec_orig", 'r"(?<!\\w)best_params\\.json"', 'r"best_params\\.json"', abs_imports=True)
    assert len(m.best_params_refs((tmp_path,), ("/skip",))[1]) == 2, "мутант без границы имени читает чужой файл — тест не слепой"
    m = load_mutant(mut_dir, "spec_orig", """(wr if re.search(r\"\"\"['"]w['"]\"\"\", s) else rd)""", "rd", abs_imports=True)
    assert m.best_params_refs((tmp_path,), ("/skip",))[0] == [], "мутант «все упоминания — чтения» не пойман"


def test_real_c1_facts_walk_forward_line_c09_marked_and_c16_no_reader():
    P = spec_run.read_tables()["S1_PROISHOZHDENIE"].set_index("id")
    wf = ROOT / "moex_volatility/results/final/code/walk_forward_full.py"
    assert "params_h{h}.json" in wf.read_text(encoding="utf-8").splitlines()[109]  # строка 110
    assert P.loc["C16", "verdict"] == "подтверждается" and "чтений 0" in P.loc["C16", "observed"] and "walk_forward_full.py:110" in P.loc["C16", "expected"]
    assert P.loc["C09", "verdict"] == spec_orig.VERDICT_DOC and "не пересчитано" in P.loc["C09", "observed"]
    assert P.loc["C15", "verdict"] == "не подтверждается" and "вне диапазона 8 из 24" in P.loc["C15", "observed"]
    assert "Вывод С1: процедура подтверждается" in (DIR / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8")

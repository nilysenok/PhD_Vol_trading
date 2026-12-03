"""L8 (142), решение (а): простой версии HAR-J на h22 нет — на графике слайда 7 и в BLOCKS строка «HAR-J (простая)» на h22 прочерк, числа точной под этой подписью нет.

Исполнение мутантов — monkeypatch (восстанавливается); живые манифесты и таблицы только читаются.
"""
import csv
import json
import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.pres import build, s_res
from models_v2.gl3v.pres.simple import problems7
from models_v2.gl3v.pres.src import BuildError, Src
from models_v2.gl3v.tab3 import blocks, calc, snap as S, spec

DASH = "—"
OT = spec.TAB


def _cells(line: str) -> list:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _chart_rows(text: str) -> tuple:
    exact = next(_cells(ln) for ln in text.splitlines() if ln.startswith("| HAR-J (точная) |"))
    simple = [_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {s_res.SIMPLE} |")]
    return exact, simple


def test_slide7_chart_simple_row_dash_on_h22_number_on_h1_h5():
    text = build.render_all(Src())["SLAJD_7.md"]
    exact, simple = _chart_rows(text)
    assert len(simple) == 1
    s = simple[0]
    assert s[1] == s[3] == s[5] == DASH  # «было» простой нет нигде; h22 «было» — прочерк
    assert s[2] != DASH and s[4] != DASH and s[6] == DASH  # итог h1, h5 — число; h22 — прочерк
    assert exact[6] != DASH and exact[6] not in s  # число точной на h22 есть в строке HAR-J и не стоит под подписью простой
    assert s[2] != exact[2] and s[4] != exact[4]  # на h1 и h5 числа простой и точной разные


def _mutant_slide7(monkeypatch, edit):
    """Подмена выхода слайда 7: `edit(text)` -> text; остальные слайды нетронуты."""
    real = build.SLIDES

    def wrap(fn):
        class _S:
            def render(self):
                return edit(fn(Src()).render())
        return lambda src: _S()

    monkeypatch.setattr(build, "SLIDES", tuple((n, wrap(f) if n == 7 else f) for n, f in real))


def test_mutant_slide7_exact_value_under_simple_label_on_h22_is_caught(monkeypatch):
    def edit(text):
        exact, _ = _chart_rows(text)
        out = []
        for ln in text.splitlines():
            if ln.startswith(f"| {s_res.SIMPLE} |"):
                c = _cells(ln)
                c[6] = exact[6]  # значение точной под подписью простой на h22
                ln = "| " + " | ".join(c) + " |"
            out.append(ln)
        return "\n".join(out) + "\n"

    _mutant_slide7(monkeypatch, edit)
    with pytest.raises(BuildError, match=r"слайд 7: \(142\): строка «HAR-J \(простая\)» — число на h1 и h5, прочерк на h22"):
        build.render_all(Src())


def test_mutant_slide7_simple_row_dash_on_h1_is_caught(monkeypatch):
    """Обратный мутант: простая потеряна на h1 графика (прочерк вместо числа) — сборка отказывает."""
    monkeypatch.setattr(s_res, "SIMPLE_H", (5,))
    with pytest.raises(BuildError, match=r"слайд 7: \(142\)"):
        build.render_all(Src())


def _blocks_text() -> str:
    return (OT / f"{spec.OUT_PREFIX}BLOCKS.md").read_text(encoding="utf-8")


def test_blocks_simple_rows_dash_on_h22_and_no_exact_number():
    lines = _blocks_text().splitlines()
    simple_idx = [i for i, ln in enumerate(lines) if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 4]
    assert len(simple_idx) == 5  # В2, В3, В4, В5, В6: h1, h5, h22
    for i in simple_idx:
        s = _cells(lines[i])
        ex = next(_cells(lines[j]) for j in range(i - 1, i - 3, -1) if lines[j].startswith("| HAR-J |"))
        assert s[1] != DASH and s[2] != DASH and s[3] == DASH  # h22 — прочерк
        assert ex[3] != DASH and ex[3] not in s  # число точной на h22 есть в основной строке и не под подписью простой


def test_blocks_by_year_has_no_simple_column_on_h22():
    text = _blocks_text()
    heads = re.findall(r"^\| год \|.*$", text, flags=re.M)
    with_simple = [h for h in heads if spec.HJR in h]
    assert len(heads) == 3 and len(with_simple) == 2  # В7: h1, h5 с колонкой простой; h22 без


def test_tab38_simple_rows_exist_only_for_h1_h5():
    t = (OT / f"{spec.OUT_PREFIX}3.8.md").read_text(encoding="utf-8")
    rows = [ln for ln in t.splitlines() if ln.startswith(("| QLIKE HAR-J (простая)", "| RMSE (×10⁴) HAR-J (простая)", "| MAE (×10⁴) HAR-J (простая)"))]
    assert len(rows) == 6 and not any("h = 22" in ln for ln in rows)  # на h22 строк простой нет вовсе
    wide = [_cells(ln) for ln in t.splitlines() if ln.startswith("| HAR-J (простая) |")]
    assert wide and all(c[-1] == DASH for c in wide)  # таблицы по горизонтам: h22 — прочерк


@pytest.fixture(scope="module")
def res():
    return calc.all_h(S.build())


def _simple_layout_problems(text: str, res: dict) -> list:
    """Оракул, независимый от `blocks.has_simple`: простая есть там, где ряды рекомендованной и точной разные (series_id манифеста), прочерк — где ряд один."""
    want = [res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"] for h in spec.HS]
    assert want == [True, True, False]
    rows = [_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 4]
    assert len(rows) == 5
    return [r for r in rows if [c != DASH for c in r[1:]] != want]


def _blocks_of(res) -> str:
    return "\n".join(blocks.v_blocks(res) + blocks.e_blocks(res)) + "\n"


def test_blocks_honest_rebuild_matches_independent_oracle(res):
    assert _simple_layout_problems(_blocks_of(res), res) == []
    assert blocks.harj_problems(_blocks_of(res), res) == []


def test_blocks_written_file_matches_independent_oracle(res):
    assert _simple_layout_problems(_blocks_text(), res) == []


def test_mutant_blocks_exact_value_under_simple_label_is_caught(monkeypatch, res):
    """Мутант: `has_simple` всегда истина — на h22 под подписью простой значение точной (ряд один). Ловят независимый оракул раскладки и `blocks.harj_problems` (после Л9 берёт наличие простой из манифеста, а не из `has_simple`)."""
    monkeypatch.setattr(blocks, "has_simple", lambda r, h: True)
    assert len(_simple_layout_problems(_blocks_of(res), res)) == 5
    assert any("число там, где простой версии нет" in b for b in blocks.harj_problems(_blocks_of(res), res))


def test_mutant_blocks_dash_on_h1_where_simple_exists_is_caught(monkeypatch, res):
    monkeypatch.setattr(blocks, "has_simple", lambda r, h: False)
    assert len(_simple_layout_problems(_blocks_of(res), res)) == 5


# ---- Л9: числа простой строки — оракул из ряда роли simple манифеста FIX_h*.json, посчитанный здесь, не функциями `tab3/simple.py` / `pres/simple.py` ----

def _f(x, nd=4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _manifest_simple(h: int) -> dict:
    d = json.loads((spec.DOCS / "FIX" / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    got = [v for v in d["versions"] if v["model"] == "HAR-J" and v.get("role") == "simple"]
    assert len(got) == 1
    return got[0]


def _loss_series(h: int, keys) -> tuple:
    """(потери QLIKE на общих ключах `keys`, прогноз f на них, потери на собственных ключах ряда) для версии роли simple — прямое чтение parquet окна full."""
    v = _manifest_simple(h)
    parts = [pd.read_parquet(spec.ROOT / p) for p in v["files_by_window"]["full"][0]]
    assert len(parts) == 1
    d = parts[0]
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"].dt.year >= 2017) & (d["date"].dt.year <= 2025) & (d["rv"] > 0)]
    own = d.assign(a=d["rv"] / d["f"] - np.log(d["rv"] / d["f"]) - 1)
    k = keys[["date", "ticker", "rv"]].merge(d[["date", "ticker", "f"]], on=["date", "ticker"], how="left")
    assert len(k) == len(keys) and k["f"].notna().all()  # ряд покрывает общие ключи
    k["a"] = k["rv"] / k["f"] - np.log(k["rv"] / k["f"]) - 1
    k["year"] = k["date"].dt.year
    return k, own


def _oracle(res: dict, h: int) -> dict:
    k, own = _loss_series(h, res[h]["keys"])
    e = k["rv"] - k["f"]
    return {"m17": k.groupby("ticker")["a"].mean().mean(), "own_m17": own.groupby("ticker")["a"].mean().mean(),
            "d1": k.groupby("year")["a"].mean().mean(), "rmse": float(np.sqrt((e ** 2).mean()) * 1e4), "mae": float(e.abs().mean() * 1e4)}


@pytest.fixture(scope="module")
def orc(res):
    return {h: _oracle(res, h) for h in (1, 5)}


def test_oracle_is_independent_and_differs_from_exact(res, orc):
    """Оракул согласован с рядом роли simple (m17 на своих ключах ≈ `m17_full_cal` манифеста при КЛ0) и отличим от числа точной на h1, h5."""
    for h in (1, 5):
        v = _manifest_simple(h)
        assert v["kl"] == "KL0" and round(orc[h]["own_m17"], 4) == round(v["m17_full_cal"], 4)
        ex = res[h]["hjx"]["row"]
        assert _f(orc[h]["m17"]) != _f(ex["qlike_m17"]) and _f(orc[h]["rmse"], 3) != _f(ex["rmse_e4"], 3) and _f(orc[h]["mae"], 3) != _f(ex["mae_e4"], 3)
    # оракул и путь построения (две независимые реализации) сходятся на честной сборке
    for h in (1, 5):
        r = res[h]["rows"]["HAR-J"]
        assert _f(orc[h]["m17"]) == _f(r["qlike_m17"]) and _f(orc[h]["d1"]) == _f(r["qlike_d1"])
        assert _f(orc[h]["rmse"], 3) == _f(r["rmse_e4"], 3) and _f(orc[h]["mae"], 3) == _f(r["mae_e4"], 3)


def _blocks_number_problems(text: str, orc: dict) -> list:
    """В2–В6: число строки «HAR-J (простая)» на h1, h5 равно оракулу из ряда роли simple; h22 — прочерк."""
    want = {"В2": lambda o: f"{_f(o['m17'])} ({_f(o['own_m17'])})", "В3": lambda o: _f(o["d1"]), "В4": lambda o: _f(o["m17"]),
            "В5": lambda o: _f(o["rmse"], 3), "В6": lambda o: _f(o["mae"], 3)}
    lines, bad = text.splitlines(), []
    for n, w in want.items():
        at = next(i for i, ln in enumerate(lines) if ln.startswith(f"**{n}**"))
        row = next(_cells(ln) for ln in lines[at:at + 12] if ln.startswith(f"| {spec.HJR} |"))
        bad += [f"{n} h{h}: {c} ≠ {w(orc[h])}" for h, c in zip((1, 5), row[1:3]) if c != w(orc[h])]
        bad += [f"{n} h22: {row[3]}"] if row[3] != DASH else []
    return bad


def _swap_simple_with_exact(text: str) -> str:
    """Мутант: в строке простой каждого блока В2–В6 на h1, h5 стоит число основной строки (точной)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 4 and lines[i - 1].startswith("| HAR-J |"):
            ex = _cells(lines[i - 1])
            lines[i] = "| " + " | ".join([spec.HJR, ex[1], ex[2], DASH]) + " |"
    return "\n".join(lines) + "\n"


def test_blocks_simple_numbers_equal_independent_oracle_written_and_rebuilt(res, orc):
    assert _blocks_number_problems(_blocks_text(), orc) == []
    assert _blocks_number_problems(_blocks_of(res), orc) == []


def test_mutant_blocks_exact_number_under_simple_label_h1_h5_is_caught_by_oracle_and_check(res, orc):
    mut = _swap_simple_with_exact(_blocks_text())
    assert mut != _blocks_text()
    bad = _blocks_number_problems(mut, orc)
    assert {b.split(" ")[0] for b in bad} == {"В2", "В3", "В4", "В5", "В6"}
    assert any("В5 h1" in b for b in blocks.harj_problems(mut, res)) and blocks.harj_problems(mut, res)  # охрана генератора тоже ловит


def test_mutant_blocks_built_from_exact_row_is_caught(res, orc, monkeypatch):
    """Мутант на уровне построения: в данных строка простой (`rows['HAR-J']`) подменена рядом точной; текст строится честным `v_blocks`/`e_blocks`."""
    mres = {h: dict(res[h], rows=dict(res[h]["rows"], **{"HAR-J": res[h]["hjx"]["row"]}), own_m17=dict(res[h]["own_m17"], **{"HAR-J": res[h]["hjx"]["own_m17"]})) for h in spec.HS}
    text = _blocks_of(mres)
    assert _blocks_number_problems(text, orc)
    assert blocks.harj_problems(text, mres)


def _slide7_number_problems(text: str, orc: dict, res: dict) -> list:
    """Слайд 7, строки простой: график (итог h1, h5 — T2019, rec), таблица 3.6 (итог М17 на общих ключах — оракул), статус (текущая М17 и ряд — манифест роли simple); h22 — прочерк."""
    t19 = {int(r["h"]): r for r in csv.DictReader(open(spec.TAB / "T2019" / "T2019.csv", encoding="utf-8")) if r["model"] == "HAR-J" and r["tag"] == "rec"}
    bad = []
    g = next(_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {spec.HJR} |") and len(_cells(ln)) == 7)
    bad += [f"график h{h}: {g[c]}" for h, c in ((1, 2), (5, 4)) if g[c] != _f(float(t19[h]["qlike_m17"]))]
    bad += ["график h22"] if g[6] != DASH else []
    for h in (1, 5):
        t = next(_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {spec.HJR} h{h} |") and len(_cells(ln)) == 6)
        if t[3] != _f(orc[h]["m17"]):
            bad.append(f"таблица 3.6 h{h}: {t[3]}")
        v = _manifest_simple(h)
        s = next(_cells(ln) for ln in text.splitlines() if ln.startswith(f"| {spec.HJR} h{h} |") and len(_cells(ln)) == 9)
        if s[1:3] != [_f(v["m17_full_cal"]), f"`{v['series_id']}, {v['kl'].replace('KL', 'КЛ')}`"]:
            bad.append(f"статус h{h}: {s[1:3]}")
    assert not any(ln.startswith(f"| {spec.HJR} h22") for ln in text.splitlines())  # на h22 строк простой нет ни в таблице 3.6, ни в статусе
    return bad


@pytest.fixture(scope="module")
def slide7():
    return build.render_all(Src())["SLAJD_7.md"]


def test_slide7_simple_numbers_equal_independent_oracle(slide7, orc, res):
    assert _slide7_number_problems(slide7, orc, res) == []
    assert _slide7_number_problems((spec.DOCS / "PRES" / "SLAJD_7.md").read_text(encoding="utf-8"), orc, res) == []  # и записанный файл


def _swap_in(text: str, prefix: str, ncells: int, pairs: dict) -> str:
    """Мутант слайда 7: в строках с префиксом и числом ячеек `ncells` ячейка с индексом i заменена на `pairs[i]` (число точной)."""
    out = []
    for ln in text.splitlines():
        c = _cells(ln) if ln.startswith(prefix) else []
        if len(c) == ncells and ln.startswith(prefix):
            h = int(c[0].rsplit("h", 1)[1]) if ncells != 7 else None
            for i, val in pairs.items():
                c[i] = val if h is None else pairs[i][h]
            ln = "| " + " | ".join(c) + " |"
        out.append(ln)
    return "\n".join(out) + "\n"


def test_mutants_slide7_exact_number_under_simple_label_chart_table_status_are_caught(slide7, orc, res):
    ex = {h: res[h]["hjx"]["row"]["qlike_m17"] for h in (1, 5)}
    exs = {h: S.exact(S.read(), "HAR-J", h) for h in (1, 5)}
    exact_row = next(_cells(ln) for ln in slide7.splitlines() if ln.startswith("| HAR-J (точная) |"))
    chart = _swap_in(slide7, f"| {spec.HJR} |", 7, {2: exact_row[2], 4: exact_row[4]})
    table = _swap_in(slide7, f"| {spec.HJR} h", 6, {3: {h: _f(ex[h]) for h in (1, 5)}})
    status = _swap_in(slide7, f"| {spec.HJR} h", 9, {1: {h: _f(exs[h]["m17_full_cal"]) for h in (1, 5)},
                                                      2: {h: f"`{exs[h]['series_id']}, {exs[h]['kl'].replace('KL', 'КЛ')}`" for h in (1, 5)}})
    for name, m in {"график": chart, "таблица 3.6": table, "статус": status}.items():
        assert m != slide7, name  # мутант меняет текст
        bad = _slide7_number_problems(m, orc, res)
        assert bad and name.split()[0] in bad[0], (name, bad)  # ловит оракул теста
        assert problems7(m, Src(), s_res.SIMPLE), name  # и охрана `pres.simple`


@pytest.mark.parametrize("which", ["график", "таблица 3.6", "статус"])
def test_mutant_slide7_build_refuses_exact_number_under_simple_label(monkeypatch, slide7, res, which):
    """Мутант в сборке слайда 7: `build.render_all` отказывает (BuildError), а не пишет слайд."""
    exact_row = next(_cells(ln) for ln in slide7.splitlines() if ln.startswith("| HAR-J (точная) |"))
    ex = {h: _f(res[h]["hjx"]["row"]["qlike_m17"]) for h in (1, 5)}
    exs = {h: S.exact(S.read(), "HAR-J", h) for h in (1, 5)}

    def edit(text):
        if which == "график":
            return _swap_in(text, f"| {spec.HJR} |", 7, {2: exact_row[2], 4: exact_row[4]})
        if which == "таблица 3.6":
            return _swap_in(text, f"| {spec.HJR} h", 6, {3: ex})
        return _swap_in(text, f"| {spec.HJR} h", 9, {1: {h: _f(exs[h]["m17_full_cal"]) for h in (1, 5)}})

    _mutant_slide7(monkeypatch, edit)
    with pytest.raises(BuildError, match=r"слайд 7"):
        build.render_all(Src())


# --- Л10-Т: строка «GJR к HAR-J» слайда 7 — собственный оракул (подпись по манифесту, процент по T2019.csv), не через pres/simple.py ---

def _own_has_simple(h: int) -> bool:
    d = json.loads((spec.DOCS / "FIX" / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    return any(v["model"] == "HAR-J" and v.get("role") == "simple" for v in d["versions"])


def _gjr_oracle() -> dict:
    rows = list(csv.DictReader(open(spec.TAB / "T2019" / "T2019.csv", encoding="utf-8")))
    out = {}
    for h in (1, 5, 22):
        has = _own_has_simple(h)
        base = [float(r["qlike_m17"]) for r in rows if int(r["h"]) == h and r["model"] == "HAR-J" and r["tag"] == ("rec" if has else "both")]
        gjr = [float(r["qlike_m17"]) for r in rows if int(r["h"]) == h and r["model"] == "GJR-GARCH" and r["tag"] == "m7"]
        assert len(base) == 1 and len(gjr) == 1
        out[h] = (f"{(gjr[0] - base[0]) / base[0] * 100:+.0f}".replace(".", ","),
                  "простая версия HAR-J" if has else "точная версия HAR-J (простой версии нет)")
    return out


def _gjr_problems(text: str) -> list:
    bad = []
    for h, (pct, label) in _gjr_oracle().items():
        rows = [_cells(ln) for ln in text.splitlines() if ln.startswith(f"| GJR-GARCH к HAR-J, % (тест 2019, h{h})")]
        if len(rows) != 1:
            bad.append(f"h{h}: строк {len(rows)}")
            continue
        if rows[0][1] != pct:
            bad.append(f"h{h}: процент {rows[0][1]} ≠ {pct}")
        if label not in rows[0][2]:
            bad.append(f"h{h}: подпись без «{label}»")
        if label.startswith("точная") and "простая версия" in rows[0][2]:
            bad.append(f"h{h}: лишняя «простая версия»")
    return bad


def _render7_direct() -> str:
    return s_res.slide7(Src()).render()


def test_gjr_row_oracle_known_values_and_labels():
    orc = _gjr_oracle()
    assert [orc[h][0] for h in (1, 5, 22)] == ["+37", "+80", "+94"]
    assert [orc[h][1].split()[0] for h in (1, 5, 22)] == ["простая", "простая", "точная"]


def test_gjr_row_honest_rebuild_and_written_slide_pass():
    assert _gjr_problems(_render7_direct()) == []
    assert _gjr_problems((spec.DOCS / "PRES" / "SLAJD_7.md").read_text(encoding="utf-8")) == []


GJR_MUTANTS = {
    "m13_label_simple_on_h22": ("vers_label", lambda h: "простая версия HAR-J"),
    "m17_label_bare": ("vers_label", lambda h: "HAR-J"),
    "m15_number_from_exact_row": ("manifest_has", lambda h: False),
}


@pytest.mark.parametrize("name", sorted(GJR_MUTANTS))
def test_mutants_gjr_row_caught_by_oracle_and_by_build(monkeypatch, name):
    attr, repl = GJR_MUTANTS[name]
    monkeypatch.setattr(s_res, attr, repl)
    assert _gjr_problems(_render7_direct()), name  # собственный оракул теста
    with pytest.raises(BuildError, match=r"слайд 7"):  # и охрана сборки
        build.render_all(Src())


def test_gjr_mutants_do_not_leak():
    assert _gjr_problems(_render7_direct()) == []


def _simple_h_problems(values: dict) -> list:
    want = tuple(h for h in (1, 5, 22) if _own_has_simple(h))
    return [f"{k}: {v} ≠ {want}" for k, v in values.items() if tuple(v) != want]


def _simple_h_modules() -> dict:
    from models_v2.gl3v.pres import s_oth, simple
    return {"s_res": s_res, "s_oth": s_oth, "simple": simple}


def test_simple_h_literals_equal_manifest_roles():
    assert [h for h in (1, 5, 22) if _own_has_simple(h)] == [1, 5]
    assert _simple_h_problems({k: m.SIMPLE_H for k, m in _simple_h_modules().items()}) == []


@pytest.mark.parametrize("mod", ["s_res", "s_oth", "simple"])
@pytest.mark.parametrize("lit", [(1, 5, 22), (1,)])
def test_mutant_simple_h_literal_is_caught(monkeypatch, mod, lit):
    mods = _simple_h_modules()
    monkeypatch.setattr(mods[mod], "SIMPLE_H", lit)
    bad = _simple_h_problems({k: m.SIMPLE_H for k, m in mods.items()})
    assert bad and mod in bad[0]

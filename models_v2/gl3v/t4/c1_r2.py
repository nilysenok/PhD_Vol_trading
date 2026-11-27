"""Р2-T4F2: ревизия r2 шкалы С гибрида (без сессий выходного дня) — таблицы, «что изменилось» против цикла 1 и доказательство «шкала О не менялась».

  python3 -W ignore -m models_v2.gl3v.t4.c1_r2 prove-o   # шкала О: пересчёт новым кодом == сохранённому побитно -> C1_R2_O_PROOF.csv (новый файл)
  python3 -W ignore -m models_v2.gl3v.t4.c1_r2           # таблицы r2, C1_R2_CHANGES.csv, C1_R2.md (только новые файлы)
  python3 -W ignore -m models_v2.gl3v.t4.c1_r2 --check   # пересборка в памяти и сверка с файлами; ничего не пишет
Числа «было» — из сохранённых таблиц цикла 1 (шкала С) и его `C1_unit_h<h>_C.pkl`; «стало» — из `C1_unit_h<h>_C.r2.pkl`. М17 и D1 — отдельно (Д7).
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17 as M17
from models_v2.gl3v.t4 import c1_data as D, c1_final as FIN, c1_out as O, c1_rep as REP, c1_run as RUN

R2 = O.REV2
NAMES = {k: v.replace("C1_", "C1_R2_") for k, v in REP.NAMES.items()}
KEYS = dict(main=["h"], years=["h", "year"], tickers=["h", "ticker"], controls=["h"], stats=["h", "base"], r1=["h", "slot", "name"])
PROOF, CHANGES, MD = O.DOC / "C1_R2_O_PROOF.csv", O.DOC / "C1_R2_CHANGES.csv", O.DOC / "C1_R2.md"
SKIP = ("abl_ids",)  # id абляций при пересчёте без регистрации (SMOKE) пусты — это не результат


def n_written() -> int:
    """N программы, записанный в `C1_R2_STATS.csv` (не растёт от записей других команд — класс № 178/215)."""
    p = O.DOC / f"{NAMES['stats']}.csv"
    return int(pd.read_csv(p)["N"].unique()[0]) if p.exists() else FIN.n_program()


def eq(a, b) -> bool:
    """Побитное равенство вложенных результатов пересчёта (словари, списки, массивы, кадры, числа; NaN = NaN)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, (pd.DataFrame, pd.Series)):
        return type(a) is type(b) and a.equals(b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=bool(np.asarray(a).dtype.kind == "f"))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    return a == b


def sha_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prove_o() -> None:
    """Шкала О: `_unit` нового кода (без регистрации) == сохранённым pkl цикла 1, величина за величиной; sha сохранённых pkl."""
    RUN.SMOKE, rows = True, []
    for h in O.H:
        new, old = RUN._unit(h, "O", RUN.branch(), None), REP.load("O", h)
        for k in old:
            if k not in SKIP:
                rows.append(dict(h=h, quantity=k, equal=eq(old[k], new[k]), saved_pkl_sha256=sha_file(O.DATA / f"C1_unit_h{h}_O.pkl")))
        rows += [dict(h=h, quantity=f"series.{k}", equal=eq(old["series"][k], new["series"][k]), saved_pkl_sha256="") for k in old["series"]]
    df = pd.DataFrame(rows)
    O.write_new(df, PROOF)
    print(df.groupby("h")["equal"].agg(["count", "all"]).to_string())


def _units() -> tuple:
    return {h: REP.load("C", h) for h in O.H}, {h: REP.load("C", h, R2) for h in O.H}


def series_stats(u: dict) -> tuple:
    """D1 всех рядов и М17 (среднее по 17 бумагам QLIKE бумаги, dev 2017–2021) на кадре единицы."""
    _, L = REP._wide(u)
    q = M17.m17(M17.per_ticker(L, list(u["series"]), D.DEV_YEARS))
    return {k: float(v) for k, v in u["d1"].items()}, {k: float(v) for k, v in q.items()}


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    num = lambda x: isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))  # noqa: E731
    return bool(np.isclose(a, b, rtol=REP.TOL, atol=REP.TOL)) if num(a) and num(b) else str(a) == str(b)


def _keyed(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    df = df.drop(columns=[c for c in ("scale",) if c in df.columns]).copy()
    df["_n"] = df.groupby(keys).cumcount()
    return df.set_index(keys + ["_n"])


def diff(old: pd.DataFrame, new: pd.DataFrame, keys: list, table: str) -> list:
    """По одной строке на каждую изменившуюся величину таблицы: ключ строки, столбец, было, стало."""
    j = _keyed(old, keys).add_suffix("|was").join(_keyed(new, keys).add_suffix("|now"), how="outer")
    cols = list(dict.fromkeys(c.rsplit("|", 1)[0] for c in j.columns))
    out = []
    for k, r in j.iterrows():
        for c in cols:
            a, b = r.get(c + "|was", np.nan), r.get(c + "|now", np.nan)
            if not _same(a, b):
                out.append(_row(table, "/".join(str(x) for x in k[:-1]), c, a, b))
    return out


def _row(table: str, key: str, q: str, a, b) -> dict:
    ok = all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in (a, b))
    return dict(table=table, key=key, quantity=q, was=a, now=b, delta=(b - a) if ok else np.nan, pct=(100 * (b / a - 1)) if ok and a else np.nan)


def changes(t: dict, old_u: dict, new_u: dict) -> pd.DataFrame:
    """Все изменившиеся величины шкалы С: таблицы цикла (было — из сохранённых CSV), D1 и М17 рядов, число строк кадра."""
    rows = []
    for k, nm in REP.NAMES.items():
        old = pd.read_csv(O.DOC / f"{nm}.csv")
        rows += diff(old[old["scale"] == "C"], t[k][t[k]["scale"] == "C"], KEYS[k], nm)
    for h in O.H:
        (do, mo), (dn, mn) = series_stats(old_u[h]), series_stats(new_u[h])
        rows += [_row("D1_ряды", f"h={h}/{k}", "D1", do.get(k, np.nan), dn.get(k, np.nan)) for k in dict.fromkeys([*do, *dn]) if not _same(do.get(k, np.nan), dn.get(k, np.nan))]
        rows += [_row("M17_ряды", f"h={h}/{k}", "M17", mo.get(k, np.nan), mn.get(k, np.nan)) for k in dict.fromkeys([*mo, *mn]) if not _same(mo.get(k, np.nan), mn.get(k, np.nan))]
        rows.append(_row("кадр", f"h={h}", "n_rows", old_u[h]["n_rows"], new_u[h]["n_rows"]))
    return pd.DataFrame(rows)


def _pivot(ch: pd.DataFrame, table: str, fmt) -> pd.DataFrame:
    g = ch[ch["table"] == table].assign(h=lambda d: d["key"].str.extract(r"h=(\d+)")[0].astype(int), s=lambda d: d["key"].str.split("/").str[1])
    return g.assign(v=lambda d: [fmt(a, b, p) for a, b, p in zip(d["was"], d["now"], d["pct"])]).pivot(index="s", columns="h", values="v").fillna("—")


def md(t: dict, ch: pd.DataFrame, proof: pd.DataFrame) -> str:  # xtask: длинная — линейный текст отчёта, каждая секция — одна строка
    f = lambda d: d.round(4).to_markdown(index=False)  # noqa: E731
    cell = lambda a, b, p: f"{a:.4f} → {b:.4f} ({p:+.2f} %)"  # noqa: E731
    nq, ok = len(proof), int(proof["equal"].sum())
    return "\n".join([
        "# Гибрид (команда 4), цикл 1, ревизия r2: шкала С без сессий выходного дня (Р2-T4F2, толкование 17)", "",
        f"Статус: разработка 2018–2021 (2017 — прогрев), исследовательский результат, до открытия теста; карточка `C1_CARD.md` sha256 {O.registered_card_sha(R2)} "
        f"(возвращена к тексту регистрации цикла 1); код ревизии sha256 {O.registered_code_sha(R2)}; N программы {t['n_prog']}. Новые id — `T4.<ступень>.C.r2`, регистрация до счёта; "
        "строки цикла 1 в реестре и ряды `*.C.h*` не тронуты.", "",
        "## Что изменено в расчёте", "- Сессия шкалы С — пн–пт с ≥ 42 барами 10:00–18:40; суббота и воскресенье, в том числе рабочие субботы, — не сессии "
        "(`c1_m10.day_table`). В складе M10 цикла 1 таких дат было 5: 2016-02-20, 2018-04-28, 2018-06-09, 2018-12-29, 2021-02-20 (карточка называла две).",
        "- Строки с целью на выходной уходят из кадра шкалы С (66 на горизонт: в кадре шкалы О таких 68, у двух бумаг на двух датах M10-сессии не было); "
        "строки с началом в выходной остаются, состояния выходного дня у них пустые (как у дат без M10-сессии). Профили слотов, пороги экстремального бара, фильтр W1-A, сдвиг 252 сессии, терцили G, L1 считаются на ряду сессий без выходных.", "",
        "## D1 (среднее годовых QLIKE; было → стало)", _pivot(ch, "D1_ряды", cell).to_markdown(), "",
        "## М17 (среднее по 17 бумагам QLIKE бумаги; было → стало; не смешивать с D1)", _pivot(ch, "M17_ряды", cell).to_markdown(), "",
        "## Структура и вердикты", f(t["main"][["h", "B0", "chain", "D1_F", "dF_vs_H_pct", "dF_vs_bestML_pct", "dF_vs_V1c_pct"]]), "",
        f(t["stats"][["h", "base", "p1", "p_holm9", "confirmed"]]), "",
        f"Изменившихся величин: {len(ch)} (`C1_R2_CHANGES.csv`: таблица, ключ, величина, было, стало). Строки `N`, `p_holm_N`, `t_star_N` в таблице статистики меняются от роста N программы, не от данных.", "",
        "## Шкала О не изменилась", f"Пересчёт шкалы О новым кодом без регистрации: {ok} из {nq} величин и рядов равны сохранённым побитно (`C1_R2_O_PROOF.csv`).", "",
        "## Ожидаемые XPASS", "`tests/test_gl3v_t4_c1_dre.py::test_card_no_weekend_sessions`; после снятия меток тестировщиком — "
        "`test_gl3v_t4_c1_pit.py::test_c1_pit_run_catches_leak_inside_l1_conversion`, `test_gl3v_t4_c1_reg.py::test_run_refuses_before_computing_when_unregistered`, "
        "`test_gl3v_t4_c1_stats.py::test_confirmed_never_true_when_chain_empty`. Красным станет `test_working_saturday_session_is_kept_by_code` — он фиксирует прежнее поведение.",
    ]) + "\n"


def build() -> tuple:
    old_u, new_u = _units()
    t = REP.tables(n_written(), ("C",), R2)
    ch = changes(t, old_u, new_u)
    return t, ch, pd.read_csv(PROOF)


def main(argv: list) -> None:
    if argv[:1] == ["prove-o"]:
        return prove_o()
    t, ch, proof = build()
    if "--check" in argv:
        bad = [nm for k, nm in NAMES.items() if not (O.DOC / f"{nm}.csv").exists() or not REP.same_table(pd.read_csv(O.DOC / f"{nm}.csv"), t[k])]
        bad += [] if CHANGES.exists() and REP.same_table(pd.read_csv(CHANGES), ch) else ["C1_R2_CHANGES"]
        bad += [] if MD.exists() and MD.read_text(encoding="utf-8") == md(t, ch, proof) else ["C1_R2.md"]
        bad += [] if proof["equal"].all() else ["шкала О: пересчёт ≠ сохранённому"]
        bad += [f"pkl шкалы О изменён: h={h}" for h in O.H if proof[(proof["h"] == h) & (proof["saved_pkl_sha256"] != "")]["saved_pkl_sha256"].iloc[0] != sha_file(O.DATA / f"C1_unit_h{h}_O.pkl")]
        print("ревизия r2: расхождения " + ", ".join(bad) if bad else "ревизия r2: сверка ок")
        sys.exit(1 if bad else 0)
    for k, nm in NAMES.items():
        O.write_new(t[k], O.DOC / f"{nm}.csv")
    O.write_new(ch, CHANGES)
    O.write_text_new(md(t, ch, proof), MD)
    print(t["main"].round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])

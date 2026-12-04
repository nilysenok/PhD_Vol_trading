"""Правило обучения N1 для отчёта: границы берутся из функции проекта `common.wf.split` (режим `diss`) на синтетических датах, не вписываются литералом.

Обучения здесь нет: `wf.split` только отбирает индексы строк. Ссылки `файл:строка` находятся поиском токена в исходнике (сдвиг строки не оставляет устаревшую ссылку).
"""
from __future__ import annotations

import pandas as pd

from ..common import wf
from ..t1s5 import calc as C5
from . import spec

MODE = "diss"  # режим движка N1: `engine.DEF["rule"]` (`t1/engine.py:18`), cfg N1 его не меняет; равенство проверяет тест
PKG = spec.ROOT / "models_v2/gl3v"
REFS = {"split": ("common/wf.py", 'if mode == "diss":', "return Step(year, train, test"),
        "t_end": ("t1/engine.py", "t_end = pd.Timestamp(rng_year - 2, 12, 31)", None),
        "model": ("t1s7/calc.py", 'st = wf.split(pr, a, 0, cfg["rule"]', "tr = tr[ok[tr]]"),
        "anchor": ("t1s5/calc.py", "def anchor(y: int, k: int)", "return y if y < S.ANCHOR0"),
        "loop": ("upr8/harj.py", "a = C5.anchor(y, sp.k)", "cache[a] = C7._model")}


def ref(key: str) -> str:
    """`файл:строка` (или `файл:от-до`) по токенам из `REFS`; токен не найден — исключение."""
    path, a, b = REFS[key]
    lines = (PKG / path).read_text(encoding="utf-8").splitlines()
    i = next(n for n, s in enumerate(lines, 1) if a in s)
    j = next(n for n, s in enumerate(lines[i - 1:], i) if b in s) if b else i
    return f"{path}:{i}" if j == i else f"{path}:{i}-{j}"


def describe(k: int, years=spec.YEARS, split=wf.split) -> list:
    """По каждому году оценки Y: якорь модели, последняя дата t обучения, год блока val (в обучение не входит), первая и последняя даты теста.
    Даты — ежедневные синтетические (2015–2025); границы дают `split` режима `diss`, расширяющееся окно (`window = None`)."""
    d = pd.Series(pd.date_range("2015-01-01", f"{max(years)}-12-31"))
    pr = pd.DataFrame({"date": d, "tp": d})
    out = []
    for y in years:
        a = C5.anchor(y, k)
        st = split(pr, a, 0, MODE, "Y", None, 0)
        last, first = pr.loc[st.train, "date"].max(), pr.loc[st.test, "date"].min()
        out.append({"year": y, "anchor": a, "train_last": last, "val_year": int(pr.loc[st.val, "date"].dt.year.iloc[0]), "test_first": first,
                    "test_last": pr.loc[st.test, "date"].max(), "gap_years": int(first.year - last.year - 1)})
    return out


def fdate(t) -> str:
    return t.strftime("%d.%m.%Y")


def text(k: int, rows: list) -> str:
    """Описание правила (раздел 7 отчёта): числа и даты — из `rows` (`describe`)."""
    ex = {r["year"]: r for r in rows}
    y0, y1 = min(ex), max(ex)
    a, b = ex[2019], ex[y1]
    return (f"- Обучение и переоценка (режим `{MODE}`, `{ref('split')}`; `{ref('t_end')}`; модель якоря — `{ref('model')}`; якорь года — `{ref('anchor')}`, цикл — `{ref('loop')}`): "
            f"модель года Y обучается на парах с датой t в годах < Y − 1, то есть t ≤ 31.12.(Y − 2) — для 2019 до {fdate(a['train_last'])}, для {y1} до {fdate(b['train_last'])}; "
            f"окно расширяющееся (`window = None`), очистки по t⁺ нет. Год Y − 1 в обучение не входит: в режиме `{MODE}` это блок val (для ранней остановки; МНК им не пользуется — `_model` берёт только `st.train`): "
            f"для 2019 это {a['val_year']}. Полных календарных лет между последней обучающей датой и началом теста: {a['gap_years']} (для 2019: {fdate(a['train_last'])} → {fdate(a['test_first'])}). "
            f"Тест — пары с датой t в году Y (для 2019: {fdate(a['test_first'])}–{fdate(a['test_last'])}). Якорь: при k = {k} модель года Y обучена на якоре Y ({y0}…{y1} — девять моделей).")


def check_text(doc: str, rows: list) -> list:
    """Проверка текста отчёта по коду: у каждого года границы обучения и тест из `describe` присутствуют в строке правила и в таблице годов."""
    bad = []
    line = next((s for s in doc.splitlines() if s.startswith("- Обучение и переоценка")), "")
    if not line:
        return ["нет строки правила обучения"]
    for r in rows:
        if r["year"] == 2019:
            for need in (fdate(r["train_last"]), fdate(r["test_first"]), f"это {r['val_year']}", f"началом теста: {r['gap_years']} ("):
                if need not in line:
                    bad.append(f"в правиле нет «{need}»")
    return bad

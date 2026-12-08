"""Z04: сборка `docs/plany/gibrid/rasshir/RASSHIR.md` из таблиц проверки (числа берутся из файлов пересчёта, не пишутся руками)."""
from __future__ import annotations

import datetime

import pandas as pd

import hashlib

from . import puti, rasshir_proverka as V, rasshir_slovar as SL

NET = [
    "Прогнозов 2014 года и первой половины 2015 — ни у кого; K14 — с 01.10.2015 (квартальные якоря, лаг оценки 0–3 мес.), опоры XGBoost — с 05.01.2015.",
    "У LightGBM, GRU, LSTM и деревьев XGBoost прогнозов до 2017 года нет: только валидационные строки 2016 (столбцы `*_nechisto`: деревья XGBoost, блок остановки LightGBM h1).",
    "Опора `st` и форма опоры XGBoost за Y2026: остатков валидации якоря 2026 в файлах нет — готовой формы нет (для опоры XGBoost есть сырой ŷ → `f_xgb_opora_exp`); обучать для этого нельзя.",
    "T2019 без числа источника: `f_harj_toch`, `f_gru`, `f_lstm`, `f_harc` (файлы T2019 есть, М17 в панели показан справочно); `f_harj_toch` h22 и `f_harc` h22 в T2019 — файла нет.",
    "Даты публикации календаря выходных сессий и даты собраний акционеров в репозитории нет; решений по ставке за 2018–2024 файла нет (нужны только даты заседаний — они есть в `cbr.csv`).",
    "HAR-C h1; прежний гибрид R14 и его слой K1s — не включены (в задании не названы; ряды гибридов не компоненты).",
]
OTSTUPLENIYA = [
    "↺ `f_st`: готового ряда в форме T2v нет; собран формулой T2v (xgbtik/st6_forms) из готовых файлов `opora_st_h*` (ŷ) и `ostatki/T28st_0` (остатки валидации). Обучения нет; М17 = источнику до 4 знаков. · откат: убрать столбец.",
    "↺ `f_harc` h22: ряд источника сырой; КЛ1 применена кодом выпуска `kal.pit.factor` по закрытым парам (t⁺ ≤ d). Это калибровка уровня, а не обучение компоненты; М17 0,723096 = 0,7231. · откат: убрать h22 у `f_harc`.",
    "↺ PRED2017: у опор форма exp(ŷ) (поправка s² для якорей до 2017 в файлах нет); HAR-C 2016 — без КЛ1. М17 этих столбцов сравнивать с формой версии нельзя.",
    "↺ Проверка сдвига: критерий «максимум при s = 0» дополнен правилом плоского профиля (разница < 0,02) и подменой данных после d — для слабо информативных столбцов корреляция шумит.",
    "↺ Прогнозы T2019 для `f_gru`, `f_lstm`, `f_harc` (h5), `f_harj_toch` (h1, h5) — из файлов `T2019/T2019.*` (отдельный прогон, столбец f_s0); `f_harj_ras`, `f_harj_k11`, `f_lgbm_bs` — файлы T2019 своих источников; `f_xgb_opora_exp`, `f_st`, `f_st_exp` — строки 2019 года общего прогона (как в записке XGBoost).",
]


def istochniki(sha: dict) -> pd.DataFrame:
    """Файлы источников: каталог остатков (сотни файлов) — одной строкой с общим sha256 отсортированного списка сумм."""
    g: dict = {}
    for k, v in sorted(sha.items()):
        k = k.replace(str(puti.UP) + "/", "")
        g.setdefault(k.rsplit("/", 1)[0] if "/ostatki/" in k else k, []).append(v)
    rows = [(k, v[0] if len(v) == 1 else hashlib.sha256("".join(v).encode()).hexdigest(), len(v)) for k, v in g.items()]
    return pd.DataFrame(rows, columns=["файл или каталог", "sha256 (каталог — сумма сумм)", "файлов"])


def md(df: pd.DataFrame, fmt=None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt.get(c, str)(v) for c, v in zip(cols, r)) + " |")
    return "\n".join(out)


def f6(v):
    return "—" if pd.isna(v) else f"{v:.6f}"


def f2(v):
    return "—" if pd.isna(v) else f"{v:.3f}"


def tablica_sdvig(sd: pd.DataFrame, panel: str) -> pd.DataFrame:
    s = sd[sd["panel"] == panel].copy()
    s["x"] = s["smax"].map(lambda v: "—" if pd.isna(v) else f"{int(v):+d}") + " " + s["verdikt"]
    w = s.pivot(index="stolbec", columns="h", values="x").reindex(columns=[1, 5, 22]).fillna("")
    por = {c: i for i, c in enumerate(V.NOVYE + V.D.CHISTYE + V.D.NECHISTO + V.SOST + V.KAL)}
    w = w.loc[sorted(w.index, key=lambda c: por.get(c, 999))]
    w.columns = [f"h{c}" for c in w.columns]
    c0 = s[s["h"] == s["h"].min()].set_index("stolbec")["s+0"]
    w["corr(s=0)"] = [f2(c0.get(i)) for i in w.index]
    return w.reset_index()


def pokrytie(pk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in pk.groupby("stolbec", sort=False):
        g = g.set_index("h")
        r = {"stolbec": c}
        for per in ("full", "T2019", "Y2026", "PRED2017"):
            r[per] = "/".join("—" if pd.isna(g.loc[h, per]) else f"{g.loc[h, per]:.2f}" for h in (1, 5, 22) if h in g.index)
        rows.append(r)
    return pd.DataFrame(rows)


def svodnaya(sv: pd.DataFrame, bez: pd.DataFrame, pk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n in list(dict.fromkeys(list(sv["ryad"]) + list(bez["ryad"]))):
        a, b = sv[(sv["ryad"] == n) & (sv["period"] == "full")].set_index("h"), bez[(bez["ryad"] == n) & (bez["period"] == "full")].set_index("h")
        m = {h: (a.loc[h, "po_paneli"] if h in a.index else b.loc[h, "m17"] if h in b.index else None) for h in (1, 5, 22)}
        ok = "да (" + str(int(a["sovpalo"].sum())) + " из " + str(len(a)) + ")" if len(a) else "числа источника нет"
        rows.append({"ryad": n, "full h1/h5/h22": "/".join("—" if v is None else f"{v:.4f}" for v in m.values()), "сошлось": ok})
    return pd.DataFrame(rows)


def zapisat(sv, bez, pk, sd, pm, panels, sha, out) -> None:
    p = [f"# RASSHIR — расширенная панель гибрида (Z04), {datetime.date.today():%d.%m.%Y}", "",
         "Статус: разработка; данные и цели позже 27.02.2026 не читались, отложенная выборка не открывалась. Построено: `python3 -m models_v2.gl3v.gibrid.rasshir --check`. Числа ниже — из файлов этого прогона.", ""]
    p += ["## 1. Проверка сдвига (Д1)", "",
          "Корреляция столбца (ln f для прогнозов) с ln RV дня d+s бумаги, s = −2…+1; последний известный день — s = 0. Вердикт: «ок» — максимум при s = 0; «плоский профиль» — максимум выше корреляции при s = 0 меньше чем на 0,02 (проверка — подменой данных); «п/п» — календари и события: проверка подменой. «утечка?» — максимум при s = +1.", "",
          "Подмена данных после d (D = 30.06.2020; различий в строках date ≤ D): " + ", ".join(f"{k}: {v}" for k, v in pm.items()) + ".", "",
          "Полные корреляции — `SDVIG_R.csv`. Панели full (2017–2025):", "", md(tablica_sdvig(sd, "full")), "", "Панели PRED2017 (2015–2016):", "", md(tablica_sdvig(sd, "PRED2017")), ""]
    p += ["## 2. Сверка М17 дополнительных рядов с источниками", "", md(sv, {"istochnik": f6, "po_paneli": f6, "sovpalo": lambda v: "да" if v else "НЕТ"}), "",
          "М17 рядов без числа в источнике (справочно; `М17_BEZ_CHISLA_R.csv`):", "", md(bez, {"m17": f6}), "",
          "Сводка — ряд, М17 full, покрытие:", "", md(svodnaya(sv, bez, pk)), "", "Покрытие ключей панели (h1/h5/h22):", "", md(pokrytie(pk)), ""]
    p += ["## 3. Словарь столбцов", "", "| столбец | смысл | источник | оговорка |", "|---|---|---|---|"]
    p += [f"| `{c}` | {a} | {b} | {d} |" for c, (a, b, d) in SL.SLOVAR.items()]
    p += ["", "sha256 прочитанных файлов (по файлам — `SHA_ISTOCHNIKOV_R.csv`):", "", md(istochniki(sha)), ""]
    p += ["## 4. Панели `data/regen/gl3v_gibrid/panel_r/`", "", md(pd.DataFrame(panels, columns=["период", "h", "строк", "v_m17 / f_harj", "sha256"])), ""]
    p += ["## 5. Чего нет", ""] + [f"{i}. {t}" for i, t in enumerate(NET, 1)]
    p += ["", "## 6. Отступления", ""] + [f"- {t}" for t in OTSTUPLENIYA]
    (out / "RASSHIR.md").write_text("\n".join(p) + "\n", encoding="utf-8")

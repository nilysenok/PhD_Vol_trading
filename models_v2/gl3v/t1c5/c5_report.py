"""T1 цикл 5 (h = 22): генератор отчёта C5_DEV.md из таблиц. python3 -m models_v2.gl3v.t1c5.c5_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; реестр цикла 5 (карточка, порядок «регистрация до результата»,
число пар по своим строкам цикла — не N программы, № 178/215). Все числа берутся из таблиц, в текст не вписаны."""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c5 import c5_run, c5_spec as S, c5_tables as T

D = T.DOCS
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
yes = lambda b: "да" if b else "нет"
md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def tables_section(st: pd.DataFrame, ct: pd.DataFrame) -> list:
    t = pd.DataFrame({"гипотеза": st["hyp"], "Δ против B0, %": st["delta"].map(lambda v: c(v, 2, True)), "лучше в годах": st["better_years"], "худший год, %": st["worst_pct"].map(lambda v: c(v, 2, True)),
                      "бумаг лучше": st["ticker_better"], "p DM": st["p1"].map(lambda v: c(v, 4)), "p Холма (m = 2)": st["p_holm"].map(lambda v: c(v, 4)),
                      "худший контроль, Δ %": st["ctrl_worst"].map(lambda v: c(v, 2, True)),
                      "решение": ["принята" if a else "не принята: " + f for a, f in zip(st["accepted"], st["failed"])]})
    d = pd.DataFrame({"гипотеза": ct["hyp"], "контроль": ct["ctrl"], "мин": ct["min"].map(lambda v: c(v, 2, True)), "медиана": ct["median"].map(lambda v: c(v, 2, True)),
                      "среднее (решает)": ct["mean"].map(lambda v: c(v, 2, True)), "q0,9": ct["q90"].map(lambda v: c(v, 2, True)), "макс": ct["max"].map(lambda v: c(v, 2, True)),
                      "реализаций": ct["n_draws"], "с Δ ≥ 0,5·Δ(H)": ct["n_ge_half"], "p по перестановкам": ct["p_perm"].map(lambda v: c(v, 4))})
    return ["## 2. Гипотезы цикла 5 против B0 = FINAL (dev, h = 22; условия 1–6 карточки)", "", md(t), "", "Гипотезы: " + "; ".join(f"{k} — {v}" for k, v in S.HYP.items()) + ".", "",
            "## 3. Контроли: L — уровень (b ≡ 1), S — сдвиг пути параметров (20 реализаций), Δ против B0, %", "", md(d), "",
            "Условие 6 смотрит на худший из двух контролей. При отрицательном Δ гипотезы условия 1–4 не проходят независимо от контроля.", ""]


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    st, ct = pd.read_csv(D / "dev_stage.csv").fillna({"failed": ""}), pd.read_csv(D / "dev_ctrl.csv")
    dec, meta = json.loads((D / "decision.json").read_text()), json.loads((D / "meta.json").read_text())
    nb, yr, m, sl = pd.read_csv(D / "dev_neigh.csv"), pd.read_csv(D / "dev_years.csv"), pd.read_csv(D / "dev_m17.csv").set_index("series"), pd.read_csv(D / "dev_slope.csv")
    fr = pd.read_csv(D / "full_ref.csv").iloc[0]
    best = st.loc[st["delta"].idxmax()]
    o = ["# C5_DEV — HAR-J, цикл 5 (h = 22): гипотезы H1–H2 (сжатие наклона), scope dev (2017–2021)", "",
         f"Статус: **разработка; независимая проверка не проводилась; результат получен.** Карточка и правило — `C5_CARD.md` (sha256 `{c5_run.R.card_sha(c5_run.CYC)[:8]}…` в `note` реестра), регистрация до счёта. "
         "Раскрытие (карточка разд. 0): гипотеза найдена после просмотра ступеней цикла 4; наклоны dev просмотрены до карточки (разд. 1); числа full гипотез не просматривались.", "",
         "## 0. Итог", "",
         f"- Принята на dev: **{dec['selected'] or 'ни одна'}** ({', '.join(k + ': ' + yes(v['accepted']) for k, v in dec['hyp'].items())}). Full не считается: ни одна гипотеза не принята.",
         f"- Лучшая по Δ на dev — {best['hyp']} ({c(best['delta'], 2, True)} %): обе гипотезы хуже FINAL на dev; контроль-уровень также хуже ({', '.join(r.ctrl + ' ' + c(r.mean, 2, True) + ' %' for r in ct.itertuples() if r.ctrl.startswith('L'))}).",
         f"- Цель М17 full ≤ {c(fr['target_M17'], 3)}: FINAL h = 22 — {c(fr['M17_full'], 4)} (D1 {c(fr['D1_full'], 4)}); цикл 5 число не меняет, цель **не достигнута** (потолок: число full — просмотр). Это второй и последний дополнительный цикл HAR-J (Ж-313 п. 10).", "",
         "## 1. Анализ dev до карточки: наклон ln y на ln f ряда B0 (2017–2021)", "",
         md(sl.assign(slope_within=sl["slope_within"].map(lambda v: c(v, 3, True)), slope_pooled=sl["slope_pooled"].map(lambda v: c(v, 3, True)))), "",
         "Остатки FINAL по годам, бумагам и уровню прогноза — `C4_DEV.md`, разд. 1."]
    o += [""] + tables_section(st, ct)
    o += ["## 4. Δ по годам dev против B0, %", "", md(yr.round(2).astype(str)), "",
          "## 5. Соседи и справочные ряды (Δ против B0, h = 22)", "",
          md(nb.assign(Qa=nb["Qa"].map(lambda v: c(v, 4)), Qb=nb["Qb"].map(lambda v: c(v, 4)), delta=nb["delta"].map(lambda v: c(v, 2, True)), p1=nb["p1"].map(lambda v: c(v, 4)),
                       worst_pct=nb["worst_pct"].map(lambda v: c(v, 2, True)))), "",
          "## 6. М17 и D1 dev (отдельные столбцы, Д7)", "", md(m.reset_index().assign(M17=lambda d: d["M17"].map(lambda v: c(v, 4)), D1=lambda d: d["D1"].map(lambda v: c(v, 4)))), "",
          "## 7. Сверки", "", f"- D1 dev B0 = {c(meta['D1_B0'], 4)}; строк на общем наборе ключей: {meta['n_rows']}.",
          "- Параметры (a, b, v) оцениваются только по закрытым парам t⁺ ≤ d, пул с 2017 года (`tests/test_gl3v_t1c5_slope.py`: известный ответ, PIT, мутации).", "",
          "## 8. Цель не достигнута: лучший результат и следующая гипотеза (Ж-313 п. 10) — не принята к счёту",
          "", f"Лучший результат цикла 5 на dev — {best['hyp']}, {c(best['delta'], 2, True)} % против FINAL (хуже). Лучший результат по цели остаётся у FINAL: М17 full {c(fr['M17_full'], 4)} против цели {c(fr['target_M17'], 3)}.", "",
          "Обоснование (по данным dev): сжатие наклона и поправка уровня, оцененные по прошлым парам, проигрывают FINAL; наклон нестабилен по годам (разд. 1), смещение меняет знак в 2020 (`C4_DEV.md`). "
          "Любая поправка с постоянным во времени параметром не адаптируется к режиму. Кандидат (не считался): уровень зависит от режима рыночной волатильности — a_режима по закрытым парам, режим — PIT-терциль ln MRV_m; "
          "контроль — перестановка метки режима и контроль-уровень; решение за дирижёром. Не проверено: ограничение суммы коэффициентов на этапе оценки (restricted LS) — это другая процедура, чем пост-калибровка цикла 5.", "",
          "## 9. Что не сделано", "", "Независимая проверка; full (нет принятой гипотезы); h = 1, 5 в этом цикле; К3 в FINAL; правка рядов и кода прежних циклов."]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    for name, want in T.build_dev().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == S.CYCLE]
    card = hashlib.sha256(c5_run.CARD.read_bytes()).hexdigest()[:8]
    regs = [r for r in rows if r["kind"] == "reg"]
    if any(f"card={card}" not in r["note"] for r in regs):
        bad.append("карточка в note реестра не совпадает с файлом")
    pairs = {(r["id"], r["h"]) for r in regs}
    if len({p for p in pairs if not p[0].startswith(S.PFX + S.FULL_ID)}) != 6 or len(pairs) > 7:
        bad.append(f"пар цикла 5: {len(pairs)} (ожидалось 6 dev + ≤ 1 full)")
    order = {r["kind"] + r["id"] + r["h"]: i for i, r in enumerate(rows)}
    if any(order[f"reg{r['id']}{r['h']}"] > order[f"res{r['id']}{r['h']}"] for r in rows if r["kind"] == "res"):
        bad.append("результат записан раньше регистрации")
    if json.loads((D / "decision.json").read_text())["selected"] is not None:
        bad.append("принята гипотеза: отчёт построен для случая «ни одна не принята»; нужен лист full")
    if (D / "C5_DEV.md").read_text() != text():
        bad.append("C5_DEV.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        T.write_dev()
        (D / "C5_DEV.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "C5 --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

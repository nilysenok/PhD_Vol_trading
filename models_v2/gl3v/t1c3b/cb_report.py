"""T1 цикл 3B: генератор отчёта C3B.md из таблиц. python3 -m models_v2.gl3v.t1c3b.cb_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; сверяет реестр цикла 3B (карточка, порядок
«регистрация до результата», число пар по своим строкам цикла — не N программы, № 178/215). Все числа берутся из таблиц, в текст не вписаны."""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c3b import cb_runner, cb_spec as S, cb_tables as T

D = T.DOCS
FULL_H = 5
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
yes = lambda b: "да" if b else "нет"


def rows_c3b() -> list:
    return [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == cb_runner.CYCLE]


def md(df: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(rows + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    st = pd.read_csv(D / "dev_stage.csv").fillna({"failed": ""}).set_index("h")
    dec, meta = json.loads((D / "decision.json").read_text()), json.loads((D / "meta.json").read_text())
    nb, dr = pd.read_csv(D / "dev_neigh.csv"), pd.read_csv(D / "dev_draws.csv")
    full = (D / "full_m17.csv").exists()
    fm = pd.read_csv(D / "full_m17.csv").set_index("series") if full else None
    acc5 = dec[str(FULL_H)]["accepted"]
    o = ["# C3B — HAR-C: корректное сравнение (лист Р3-HARC), h = 5 основной, h = 22 справочно, scope dev (2017–2021) и full h = 5", "",
         "Статус: **разработка; независимая проверка не проводилась; результат получен.** Спецификация — `SPEC_HARC.md`, карточка и правило — `C3B_CARD.md` "
         f"(sha256 `{cb_runner.card_sha()[:8]}…` в `note` реестра), регистрация до счёта. Раскрытие (карточка разд. 0): цифры цикла 3 были известны до карточки; "
         "основной контроль задан владельцем (Ж-313 п. 3), порог 0,5 — из карточки цикла 3.", "", "## 1. Три строки (h = 5, шкала О)", ""]
    full_tab = "full не считается: ступень не принята на dev" if not full else f"{c(fm.loc['HARC-F', 'M17'], 4)} (D1 {c(fm.loc['HARC-F', 'D1'], 4)}, `T1-C3B-HARC-F`)"
    final = ("HAR-C — кандидат (принята на dev при основном контроле); финальная остаётся HAR-J до независимой проверки" if acc5
             else "HAR-J (HAR-C при основном контроле не принята)")
    o += [md(pd.DataFrame({"строка": ["HAR-J (FINAL)", "HAR-C (модификация HAR-J)", "Решение о финальной эконометрической спецификации h5 (толкование (25))"],
                           "М17 full": [c(fm.loc["FINAL", "M17"], 4) if full else "не считалось", full_tab, final],
                           "статус": ["результат получен; цель 0,740 не достигнута" if full and fm.loc["FINAL", "M17"] > 0.740 else "результат получен",
                                      "результат получен, ждёт независимой проверки", "решение по правилу карточки; независимая проверка — вне листа"]})), "",
          "Полное решение — не «таргет достигнут»: статус по (29) требует независимой проверки. Число full — просмотр (потолок): выбор делался на dev.", "",
          "## 2. Dev: HAR-C против B0 = FINAL и условия правила (основной контроль — сдвиг всего блока C, 20 реализаций)", ""]
    t = pd.DataFrame({"h": st.index, "Δ HAR-C, %": [c(v, 2, True) for v in st["delta"]], "лучше в годах": st["better_years"], "худший год, %": [c(v, 2, True) for v in st["worst_pct"]],
                      "бумаг лучше": st["ticker_better"], "p DM": [c(v, 4) for v in st["p1"]], "контроль: среднее Δ, %": [c(v, 2, True) for v in st["ctrl_mean"]],
                      "условия 1–6": ["выполнены" if a else "не выполнено: " + f for a, f in zip(st["accepted"], st["failed"])], "решение": ["принята" if a else "не принята" for a in st["accepted"]]})
    o += [md(t), "", "## 3. Контроль по всему распределению (20 сдвигов), Δ против B0, %", ""]
    ctrl = pd.DataFrame({"h": st.index, "мин": [c(v, 2, True) for v in st["ctrl_min"]], "медиана": [c(v, 2, True) for v in st["ctrl_median"]], "среднее (решает)": [c(v, 2, True) for v in st["ctrl_mean"]],
                         "q0,9": [c(v, 2, True) for v in st["ctrl_q90"]], "макс": [c(v, 2, True) for v in st["ctrl_max"]], "реализаций с Δ ≥ 0,5·Δ(HAR-C)": [f"{n} из {m}" for n, m in zip(st["n_ge_half"], st["n_draws"])],
                         "p по перестановкам": [c(v, 4) for v in st["p_perm"]]})
    o += [md(ctrl), "", f"p по перестановкам = (1 + #{{Δ_j ≥ Δ HAR-C}})/(1 + {S.K_DRAWS}); при отсутствии реализаций выше HAR-C это минимум {c(1 / (1 + S.K_DRAWS), 4)} — разрешающая способность 20 реализаций. "
          "**Оговорка:** контроль уничтожает весь блок ln C — в модели остаются только свободные члены бумаг, поэтому он заметно хуже B0 (содержащей ln RV) и условие 6 выполняется заведомо; "
          "оно показывает, что эффект HAR-C привязан ко времени блока, но **не отделяет вклад C от вклада RV** — это делает строка K6x0 в разд. 5.", "",
          "## 4. Прежние версии контроля — **отступление от предрегистрации, обе версии**", ""]
    old = pd.DataFrame([{"h": h, "контроль": k, "Δ против B0, %": c(st.loc[h, f"old_{k}_delta"], 2, True), "% эффекта HAR-C": c(st.loc[h, f"old_{k}_share_pct"], 0),
                         "решение при этом контроле": "принята" if st.loc[h, f"old_{k}_accepted"] else "не принята"} for h in st.index for k in S.OLD])
    o += [md(old), "", "Обе версии читаются из закрытых рядов (C-HARC-sh — цикл 3, сдвиг поправки на 22 строки; C-K6d-sh — цикл 2, содержит проверяемый блок) и в решении не участвуют.", "",
          "## 5. База без проверяемого блока (п. 2 в) и соседи", ""]
    o += [md(nb.assign(Qa=nb["Qa"].map(lambda v: c(v, 4)), Qb=nb["Qb"].map(lambda v: c(v, 4)), delta=nb["delta"].map(lambda v: c(v, 2, True)), p1=nb["p1"].map(lambda v: c(v, 4)),
                       worst_pct=nb["worst_pct"].map(lambda v: c(v, 2, True)))), "",
          f"K6x0 (HAR на RV без блока скачков) **не равна FINAL побитно**: h = 5 — {yes(meta['5']['k6x0_equals_b0_bitwise'])}, max |Δ ln F| {c(meta['5']['max_abs_dlnf_k6x0_vs_b0'], 4)}; "
          f"h = 22 — {yes(meta['22']['k6x0_equals_b0_bitwise'])}, {c(meta['22']['max_abs_dlnf_k6x0_vs_b0'], 4)}. Строка «K6x0 → HAR-C» — вклад замены RV на C.", "",
          "## 6. Сверки", "",
          f"- Ряд HAR-C цикла 3B совпадает с рядом `T1-C3-HARC` побитно: h = 5 — {yes(meta['5']['harc_equals_c3_harc_bitwise'])}, h = 22 — {yes(meta['22']['harc_equals_c3_harc_bitwise'])}.",
          f"- Строк панели dev с C ≤ 0 (Д4, подстановок сверх `lg` нет): {meta['n_c_nonpositive_dev_panel_rows']}.",
          f"- Таблица лагов — `dev_lags.csv` (seed {S.SEED}); распределение Δ по реализациям — `dev_draws.csv` ({len(dr)} строк); М17 dev — `dev_m17.csv`.", ""]
    o += ["## 7. Full h = 5", "", "full не считается: ступень не принята на dev." if not full else
          md(pd.read_csv(D / "full_dm.csv").assign(delta_D1=lambda x: x["delta_D1"].map(lambda v: c(v, 2, True)), t_nw=lambda x: x["t_nw"].map(lambda v: c(v, 2)), p1=lambda x: x["p1"].map(lambda v: c(v, 4)))),
          "", "Full — просмотр (потолок), в диссертацию без решения владельца не идёт; h = 22 full не считается (справочный горизонт).", "",
          "## 8. Что не сделано", "", "Независимая проверка; h = 1; К3 в FINAL; правка рядов и кода цикла 3."]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    for name, want in T.build_dev().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    rows = rows_c3b()
    card = hashlib.sha256(cb_runner.CARD.read_bytes()).hexdigest()[:8]
    regs = [r for r in rows if r["kind"] == "reg"]
    if any(f"card={card}" not in r["note"] for r in regs):
        bad.append("карточка в note реестра не совпадает с файлом")
    pairs = {(r["id"], r["h"]) for r in regs}
    if len({p for p in pairs if p[0] != S.PFX + S.FULL_ID}) != 4 or len(pairs) > 5:
        bad.append(f"пар цикла 3B: {len(pairs)} (ожидалось 4 dev + ≤ 1 full)")
    order = {r["kind"] + r["id"] + r["h"]: i for i, r in enumerate(rows)}
    if any(order[f"reg{r['id']}{r['h']}"] > order[f"res{r['id']}{r['h']}"] for r in rows if r["kind"] == "res"):
        bad.append("результат записан раньше регистрации")
    acc = json.loads((D / "decision.json").read_text())[str(FULL_H)]["accepted"]
    if (D / "full_m17.csv").exists() != acc:
        bad.append("full_m17.csv обязан быть тогда и только тогда, когда принято на dev (h = 5)")
    if (D / "full_m17.csv").exists() and any((D / n).read_text() != w for n, w in T.build_full([FULL_H]).items()):
        bad.append("full: таблицы не совпадают с пересборкой")
    if (D / "C3B.md").read_text() != text():
        bad.append("C3B.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        (D / "C3B.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "C3B --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""T1 C3B_ADD1: генератор отчёта C3B_ADD1.md из таблиц. python3 -m models_v2.gl3v.t1c3b.ad_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; сверяет реестр цикла 3B1 (карточка, порядок «регистрация до результата»,
4 пары по своим строкам цикла — не N программы, № 178/215). Все числа берутся из таблиц, в текст не вписаны. Основной вердикт C3B (`decision.json`) не читается и не меняется."""
from __future__ import annotations

import hashlib
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c3b import ad_engine as E, ad_run, ad_tables as T, cb_spec

D = T.DOCS
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def survives(r) -> bool:
    """Эффект C «переживает сильный контроль» (карточка ADD1 разд. 2): среднее сдвигов < 0,5·Δ(RC) и p по перестановкам — минимум 1/(1 + K)."""
    return bool(r["ctrl_mean"] < cb_spec.CTRL_SHARE * r["delta"] and r["p_perm"] <= 1.0 / (1 + cb_spec.K_DRAWS) + 1e-12)


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    st, jb, ver = (pd.read_csv(D / f"add1_{k}.csv") for k in ("stage", "jblock", "verifier"))
    sk = st[st["base"] == "K6x0"].set_index("h")
    ctl = pd.DataFrame({"h": st["h"], "база": st["base"], "Δ RC, %": st["delta"].map(lambda v: c(v, 2, True)), "лучше в годах": st["better_years"], "худший год, %": st["worst_pct"].map(lambda v: c(v, 2, True)),
                        "бумаг лучше": st["ticker_better"], "p DM": st["p1"].map(lambda v: c(v, 4)), "сдвиги: мин": st["ctrl_min"].map(lambda v: c(v, 2, True)),
                        "медиана": st["ctrl_median"].map(lambda v: c(v, 2, True)), "среднее": st["ctrl_mean"].map(lambda v: c(v, 2, True)), "макс": st["ctrl_max"].map(lambda v: c(v, 2, True)),
                        "с Δ ≥ 0,5·Δ(RC)": [f"{n} из {m}" for n, m in zip(st["n_ge_half"], st["n_draws"])], "p по перестановкам": st["p_perm"].map(lambda v: c(v, 4)),
                        "доля эффекта, %": st["ctrl_share_pct"].map(lambda v: c(v, 0))})
    cmp_ = pd.DataFrame([{"h": r.h, "Δ RC против K6x0: мой / проверяющего": f"{c(sk.loc[r.h, 'delta'], 2, True)} / {c(r.delta_RC_vs_K6x0, 2, True)}",
                          "макс сдвигов: мой / проверяющего": f"{c(sk.loc[r.h, 'ctrl_max'], 2, True)} / {c(r.max_shifts_vs_K6x0, 2, True)}",
                          "p по перестановкам: мой / проверяющего": f"{c(sk.loc[r.h, 'p_perm'], 3)} / {c(r.p_perm, 3)}"} for r in ver.itertuples()])
    j = jb.assign(**{"share_le_1e-10": jb["share_le_1e-10"].map(lambda v: c(100 * v, 1)), "ln_sentinel": jb["ln_sentinel"].map(lambda v: c(v, 2, True)), "median_fill_value": jb["median_fill_value"].map(lambda v: f"{v:.6f}".replace(".", ","))})
    m = pd.read_csv(D / "add1_m17.csv")
    o = ["# C3B_ADD1 — дополнения к C3B после просмотра (лист Р3-T1H): сильный контроль HAR-C, J-блок FINAL, заполнение пропусков", "",
         f"Статус: **после просмотра; разработка; независимая проверка не проводилась; результат получен.** Карточка — `C3B_ADD1_CARD.md` (sha256 `{ad_run.R.card_sha(ad_run.CYC)[:8]}…` в `note` реестра), регистрация до счёта (цикл `3B1`). "
         "Метка «после просмотра»: гипотеза и исход проверяющего известны до карточки (карточка, разд. 0). **Основной вердикт C3B не менялся**: основной контроль (сдвиг всего блока ln C), порог 0,5, `decision.json` и `C3B.md` — как были.", "",
         "## 1. Сильный контроль: сдвиг только блока ln C при сохранённом ln RV (dev 2017–2021)", "",
         f"Модель RC = ln RV (d, w, m) + ln C (d, w, m); контроль SC — тот же дизайн, блок ln C сдвинут циклически внутри бумаги ({cb_spec.K_DRAWS} реализаций, seed {cb_spec.SEED}, те же лаги, что у основного контроля). База без проверяемого компонента — K6x0 (RV без C).", "", md(ctl), "",
         "Чтение: " + "; ".join(f"h = {h}: эффект C {'переживает' if survives(sk.loc[h]) else 'не переживает'} сильный контроль (среднее сдвигов {c(sk.loc[h, 'ctrl_mean'], 2, True)} % против Δ RC {c(sk.loc[h, 'delta'], 2, True)} %, "
                                          f"{sk.loc[h, 'n_ge_half']} из {sk.loc[h, 'n_draws']} реализаций ≥ 0,5·Δ, p {c(sk.loc[h, 'p_perm'], 4)})" for h in sk.index) + ". Критерий объявлен до счёта (карточка ADD1, разд. 2).", "",
         "Сверка с независимой реализацией проверяющего (`VERIFY_R3_HG.md`):", "", md(cmp_), "",
         "## 2. J-блок FINAL: ln с границей 1e-10 и заполнение пропусков (панель dev)", "", md(j), "",
         "Столбцы `jump`, `jump_annualized` — те же нули (J = 0); у лаговых — на строки в начале бумаги приходятся пропуски, которые заполняются медианой обучающей части (≤ 31.12.2017, все бумаги); значения — в таблице. "
         "Спецификация — `SPEC_HARC_ADD1.md`: «HAR-C лучше FINAL» складывается из отказа от нестандартного J-блока (K6x0 против B0) и замены RV на C (HAR-C против K6x0, разд. 5 `C3B.md`).", "",
         "## 3. М17 и D1 dev (отдельные столбцы, Д7)", "", md(m.assign(M17=m["M17"].map(lambda v: c(v, 4)), D1=m["D1"].map(lambda v: c(v, 4)))), "",
         "## 4. Что не сделано", "", "Независимая проверка; full; h = 1; правка рядов и кода C3B."]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    for name, want in T.build_dev().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == E.CYCLE]
    card = hashlib.sha256(ad_run.CARD.read_bytes()).hexdigest()[:8]
    regs = [r for r in rows if r["kind"] == "reg"]
    if any(f"card={card}" not in r["note"] for r in regs):
        bad.append("карточка в note реестра не совпадает с файлом")
    if len({(r["id"], r["h"]) for r in regs}) != 4:
        bad.append("пар цикла 3B1: ожидалось 4")
    order = {r["kind"] + r["id"] + r["h"]: i for i, r in enumerate(rows)}
    if any(order[f"reg{r['id']}{r['h']}"] > order[f"res{r['id']}{r['h']}"] for r in rows if r["kind"] == "res"):
        bad.append("результат записан раньше регистрации")
    if (D / "C3B_ADD1.md").read_text() != text():
        bad.append("C3B_ADD1.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        T.write_dev()
        (D / "C3B_ADD1.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "C3B_ADD1 --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

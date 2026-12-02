"""Р11-K1P: счёт и отчёт потолка идеального знания гэпа на h5, h22 (`K1_POTOLOK.md`, `K1_POTOLOK.csv`). `python3 -W ignore -m models_v2.gl3v.t4k1p.rep --write | --check` (--check только читает: пересчёт равен файлам).
Читает входы t4k1 (PIN рядов гибрида, свод Д8, закрытия, точные версии моделей FIX); данные >= 2026-03-02 и сеть не используются; реестр не пишется."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data as D, reestr
from models_v2.gl3v.stat import ni_fix as NI
from models_v2.gl3v.t4k1 import calc as CA, events as E, inp, layer as L
from models_v2.gl3v.t4k1p import calc as K
from models_v2.gl3v.t4k1s import events as KS
from scripts import div_svod as DS

OUT = reestr.ROOT / "docs/otchety/gl3v/T4/K1"
HS = (5, 22)
MDE = {5: 0.91, 22: 1.47}
WIN = {"dev": ("dev", tuple(range(2017, 2022))), "full": ("full", tuple(range(2017, 2026))), "2022-2025": ("full", (2022, 2023, 2024, 2025))}
VARS = {"ORA": "оракул: все события, без PIT, P накануне гэпа", "ORAd": "оракул с ценой P_d (как K1), без PIT", "K1": "K1: дата рекомендации ≤ d, строгий набор Д8 (P_d)", "K1s": "K1s: утверждение по закону (реестр − 10 дн.) ≤ d (P_d)"}
FIX = reestr.ROOT / "docs/otchety/gl3v/FIX"
MIN_PER_EVENT = {"ручной": (25, 40), "полуавтоматический": (6, 10)}   # минут на событие: оценка, не измерение
FIXED_H = {"ручной": 8, "полуавтоматический": 24}                     # часов разовой подготовки (реестр источников, шаблон выписки / сборщик и проверки)


def bases(h: int, scope: str, key: pd.DataFrame) -> dict:
    out = {"гибрид " + inp.base_ids(h, "main")[0]: [key["lb0"].to_numpy(float)]}
    for n in inp.MODELS_OF[h]:
        fs, _ = inp.model_frames(h, n, key, scope)
        out[inp.MODEL_NAMES[n]] = [np.log(f) for f in fs]
    return out


def g2_all(key: pd.DataFrame, X: dict) -> dict:
    kk = key[["date", "ticker", "tp"]].reset_index(drop=True)
    ae = K.all_events()
    ev = E.with_gap(ae[ae["ticker"].isin(list(X["cal_t"]))].reset_index(drop=True), X["cal"])
    ev = ev[ev["gap"] >= pd.Timestamp("2017-01-01")].reset_index(drop=True)      # гэпы 2015–2016 — до начала панели, строк не имеют
    ks = E.with_gap(KS.load(True), X["cal"])
    return {"ORA": K.oracle_g2(key, K.prev_close(ev, X["cal_t"], X["close"])), "ORAd": E.g2_rows(kk, ev, X["close"]), "K1": E.g2_rows(kk, X["strict"], X["close"]), "K1s": E.g2_rows(kk, ks, X["close"]),
            "_n_events": len(ev), "_n_nop": int(K.prev_close(ev, X["cal_t"], X["close"])["p"].isna().sum())}


def compute() -> dict:
    res = dict(rows=[], top=[], tick=[], ev=[])
    for h in HS:
        main = inp.base_ids(h, "main")[0]
        keys, Xs, G = {}, {}, {}
        for sc in ("dev", "full"):
            keys[sc] = inp.base_key(h, main, sc)
            Xs[sc] = CA.scope_inputs(sc)
            G[sc] = g2_all(keys[sc], Xs[sc])
        inp.check_expected(h, main, keys["dev"])
        B = {sc: bases(h, sc, keys[sc]) for sc in ("dev", "full")}
        for w, (sc, years) in WIN.items():
            key, yr = keys[sc], pd.to_datetime(keys[sc]["date"]).dt.year.to_numpy()
            mask, y, t = np.isin(yr, years), keys[sc]["y"].to_numpy(float), keys[sc]["ticker"].to_numpy()
            for bn, lfs in B[sc].items():
                q0 = np.mean([K.qlike_row(y, lf) for lf in lfs], axis=0)
                m0 = K.m17_q(t, yr, q0, years)
                for v in VARS:
                    g = G[sc][v]
                    q1 = np.mean([K.qlike_row(y, K.layered(lf, g)) for lf in lfs], axis=0)
                    m1 = K.m17_q(t, yr, q1, years)
                    res["rows"].append(dict(table="potolok", h=h, base=bn, window=w, variant=v, key="", m17_base=m0, m17_var=m1, delta_pct=K.delta_pct(m0, m1), n_rows=int(((g > 0) & mask).sum()), share=np.nan, mde=MDE[h]))
                    if v == "ORA" and w in ("dev", "full") and bn.startswith("гибрид"):
                        c = K.contributions(t, q0, q1, mask)
                        d = pd.DataFrame({"tp": key["tp"].to_numpy(), "t": t, "c": c, "on": (g > 0) & mask})
                        by = d.groupby("tp")["c"].sum().sort_values(ascending=False)
                        res["top"].append(dict(table="top5", h=h, base=bn, window=w, variant="ORA", key=";".join(str(x.date()) for x in by.index[:5]), n_rows=int(d["on"].sum()), share=float(by.iloc[:5].sum() / by.sum())))
                        for tk, s in d.groupby("t"):
                            res["tick"].append(dict(table="ticker", h=h, base=bn, window=w, variant="ORA", key=tk, n_rows=int(s["on"].sum()), share=float(s["c"].sum() / c.sum())))
        res["ev"].append(dict(table="sobytiya", h=h, base="", window="dev+full", variant="ORA", key="событий с датой гэпа dev / full; без цены накануне", n_rows=G["dev"]["_n_events"], share=float(G["full"]["_n_events"]), m17_base=float(G["dev"]["_n_nop"] + G["full"]["_n_nop"])))
    return res


def inventory() -> dict:
    """Календарь репозитория без сети: события, метки времени, типы источников (по названию), число событий, для которых известна дата собрания в примечании."""
    s = pd.read_csv(E.EV.SVOD, parse_dates=["record_date", "announce_pit"])
    s = s[(s["record_date"] < E.READ_END) & (s["record_date"].dt.year >= 2017) & s["ticker"].isin(list(D.TICKERS))]
    g = s[(s["godna_korr"].astype(int) == 1) & (s["dps_rub"] > 0)]
    rows = [r for r in DS.chitat() if r["ticker"] in D.TICKERS and pd.Timestamp(r["record_date"]) >= pd.Timestamp("2017-01-01") and pd.Timestamp(r["record_date"]) < E.READ_END]
    tip = pd.Series([str(r.get("tip_istochnika") or "—") for r in rows]).value_counts()
    note = sum(bool(re.search(r"ГОСА|ВОСА|собрани", str(r.get("primechanie") or ""), re.I)) for r in rows)
    per = pd.DataFrame({"svod_all": s.groupby("ticker").size(), "godna": g.groupby("ticker").size(), "godna_2017_2021": g[g["record_date"].dt.year <= 2021].groupby("ticker").size(),
                        "godna_2022_2025": g[g["record_date"].dt.year >= 2022].groupby("ticker").size(), "s_rekomendaciej": g[g["announce_pit"].notna()].groupby("ticker").size()}).fillna(0).astype(int)
    lag = (g["record_date"] - g["announce_pit"]).dt.days.dropna()
    return dict(per=per, tip=tip, note=int(note), n_sverka=len(rows), lag=lag, n=int(len(g)), n_bez_ann=int(g["announce_pit"].isna().sum()))


def exact_fp(h: int) -> str:
    """Отпечаток входов из манифеста FIX: точные версии моделей горизонта h (id, КЛ, sha256 файлов рядов). Не зависит от номера выпуска, ролей простых версий и подписей: красным становится только при смене самих рядов (класс № 178 / 215)."""
    out = []
    for n in inp.MODELS_OF[h]:
        v = NI.exact_version(h, inp.MODEL_NAMES[n])
        paths = sorted(set(v["series"]) | {p for w in (v.get("files_by_window") or {}).values() for g in w for p in g})
        out.append([n, v["series_id"], v["kl"], [hashlib.sha256((reestr.ROOT / p).read_bytes()).hexdigest() for p in paths]])
    return hashlib.sha256(json.dumps(out, ensure_ascii=False).encode("utf-8")).hexdigest()


def shas() -> dict:
    out = {"свод Д8": inp.sha_file(E.EV.SVOD), "corporate_actions": inp.sha_file(E.CORP), "точные версии FIX h5": exact_fp(5), "точные версии FIX h22": exact_fp(22)}
    out.update({f: inp.sha_file(inp.T4 / f) for f in ("T4C9H5.F.full_h5.parquet", "T4C9H22.F.full_h22.parquet")})
    for n in ("calc.py", "rep.py"):
        out["код " + n] = inp.sha_file(Path(__file__).with_name(n))
    return out


def f(x, n=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}".replace(".", ",")


def build() -> dict:
    R, inv = compute(), inventory()
    df = pd.DataFrame(R["rows"])
    sh = shas()
    md = ["# K1_POTOLOK — потолок идеального знания дивидендного гэпа на h5 и h22 (Ж-325 п. 3, толкование (137))", "",
          "Статус: **потолок, исследование, разработка**. Верхняя граница, а не результат; в выпуск и в реестр не входит (оракул ничего не выбирает). Шкала О, М17 = среднее QLIKE по 17 бумагам; плюс — оракул лучше базы, % (не bps). Dev = 2017–2021 (t⁺ ≤ 31.12.2021); full и 2022–2025 — просмотр.",
          "Данные >= 2026-03-02, `data/fwd*`, `test_locked/`, сеть не использовались. Входы (sha256, 12 знаков): " + "; ".join(f"{k} `{v[:12]}`" for k, v in sh.items()) + ".", "",
          "## Что считалось", "",
          "- **Оракул ORA:** на дате гэпа t⁺ известен g = ln(1 − D/P), D — сумма выплат бумаги на эту дату (все годные события свода репозитория, без строгого набора Д8 и без отсева PIT; DPS VTBR до консолидации × 5000), P — закрытие предыдущей сессии своей бумаги. F = F⁰ + g² на строке t⁺ = дата гэпа (в уровнях).",
          "- ↺ **Окно цели.** Цель шкалы О на h5/h22 — RV одного дня d + h (не среднее окна), поэтому Σ g² в окне [d+1, d+h] равна g² дня d + h; гэп внутри окна, но не на его конце, цель не меняет. Откат: цель окна (шкала Ц) — других баз в выпуске нет.",
          "- **ORAd** — тот же оракул, но цена P_d (закрытие дня прогноза, как в K1): отделяет эффект цены накануне от эффекта снятия PIT. **K1** — прежний слой по дате рекомендации СД (строгий набор Д8, P_d), **K1s** — слой по утверждению (реестр − 10 дн., ст. 42 закона об АО).",
          "- **Базы:** гибрид h5 F5c и h22 HS22 (выпуск R12, PIN рядов), точные HAR-J, XGBoost, LightGBM (+ HAR-C на h5) из манифестов FIX, потери по зёрнам усредняются (№ 221).",
          "- **Чем отличается от прежнего «потолка» K1 (+6,5 / +4,1 % dev):** то число — K1 с датой рекомендации ≤ d и строгим набором Д8 (P_d). Оракул снимает оба условия и берёт цену накануне гэпа. Различие видно по строкам ORA, ORAd, K1 ниже: на dev оно мало (дата рекомендации строк не отсекает; ORA ≈ ORAd — цена накануне против P_d почти не меняет g²), основная разница — 7 событий, подтверждённых только агрегаторами. Поэтому «+6,5 / +4,1 %» уже было потолком идеального знания по данным репозитория, а не реализуемым эффектом.", ""]
    for h in HS:
        md += [f"## h{h}: потолок против базы (MDE {f(MDE[h])} %)", "", "| база | окно | М17 база | ORA | Δ ORA, % | Δ ORAd, % | Δ K1, % | Δ K1s, % | строк ORA | выше MDE |", "|---|---|---|---|---|---|---|---|---|---|"]
        for (bn, w), g in df[df["h"] == h].groupby(["base", "window"], sort=False):
            d = g.set_index("variant")
            md.append(f"| {bn} | {w} | {f(d.loc['ORA','m17_base'], 5)} | {f(d.loc['ORA','m17_var'], 5)} | {f(d.loc['ORA','delta_pct'])} | {f(d.loc['ORAd','delta_pct'])} | {f(d.loc['K1','delta_pct'])} | {f(d.loc['K1s','delta_pct'])} | {int(d.loc['ORA','n_rows'])} | {'да' if d.loc['ORA','delta_pct'] > MDE[h] else 'нет'} |")
        md.append("")
    top = pd.DataFrame(R["top"])
    md += ["## Концентрация (гибрид, ORA)", "", "| h | окно | строк с событием | доля эффекта на топ-5 дат гэпа | топ-5 дат |", "|---|---|---|---|---|"]
    md += [f"| {r.h} | {r.window} | {r.n_rows} | {f(100 * r.share, 1)} % | {r.key} |" for r in top.itertuples()]
    tick = pd.DataFrame(R["tick"])
    md += ["", "## По бумагам (гибрид, ORA, dev): строки с событием и доля эффекта", "", "| бумага | h5 строк | h5 доля, % | h22 строк | h22 доля, % |", "|---|---|---|---|---|"]
    td = tick[tick["window"] == "dev"].pivot(index="key", columns="h", values=["n_rows", "share"])
    md += [f"| {t} | {int(td.loc[t, ('n_rows', 5)])} | {f(100 * td.loc[t, ('share', 5)], 1)} | {int(td.loc[t, ('n_rows', 22)])} | {f(100 * td.loc[t, ('share', 22)], 1)} |" for t in td.index]
    ev = pd.DataFrame(R["ev"])
    md += ["", f"События календаря (все годные, 17 бумаг) с датой гэпа от 2017-01-01: dev {int(ev.iloc[0].n_rows)}, full {int(ev.iloc[0].share)} (на h5 и h22 одинаково); без цены накануне гэпа (g² = 0): {int(ev.iloc[0].m17_base)} (dev + full вместе). Строк слоя («строк ORA» в таблицах) может быть меньше событий: у события нет строки пары с t⁺ = дата гэпа (граница панели, y ≤ 0) или две выплаты бумаги попали на один день гэпа. MGNT 2021-12-29 на dev теряется по календарю (раскрыто в K1_DEV).", ""]
    md += trud(inv, df)
    csv = pd.concat([df, top, tick, ev, trud_csv(inv)], ignore_index=True)
    return {"K1_POTOLOK.md": "\n".join(md) + "\n", "K1_POTOLOK.csv": csv.to_csv(index=False, float_format="%.10g")}


def trud(inv: dict, df: pd.DataFrame) -> list:
    d = df[(df["window"] == "dev") & df["base"].str.startswith("гибрид")].set_index(["h", "variant"])
    lag = inv["lag"]
    md = ["## Реализуемая часть потолка (гибрид, dev)", "", "| h | ORA, % | K1 (рекомендация ≤ d), % | доля потолка | K1s (утверждение ≤ d, граница по закону), % | строк K1s |", "|---|---|---|---|---|---|"]
    for h in HS:
        o, k, s = d.loc[(h, "ORA"), "delta_pct"], d.loc[(h, "K1"), "delta_pct"], d.loc[(h, "K1s"), "delta_pct"]
        md.append(f"| {h} | {f(o)} | {f(k)} | {f(100 * k / o, 0)} % | {f(s)} | {int(d.loc[(h, 'K1s'), 'n_rows'])} |")
    kr = {h: d.loc[(h, "K1"), "n_rows"] for h in HS}
    md += ["", f"Дата утверждения в K1s — верхняя граница по закону (реестр − 10 дней). Гэп наступает через h сессий после d (≈ 7 календарных дней на h5, ≈ 31 на h22): на h5 день d почти всегда позже границы, слой доступен ({int(d.loc[(5, 'K1s'), 'n_rows'])} строк из {int(d.loc[(5, 'ORA'), 'n_rows'])}), на h22 граница почти никогда не достигнута ({int(d.loc[(22, 'K1s'), 'n_rows'])} строк). Фильтр по дате рекомендации сам строк не отсекает (K1: {int(kr[5])} и {int(kr[22])} строк против {int(d.loc[(5, 'ORA'), 'n_rows'])} и {int(d.loc[(22, 'ORA'), 'n_rows'])} у оракула; разница — события, подтверждённые только агрегаторами, Д8): рекомендация известна за {f(float(lag.quantile(.1)), 0)}–{f(float(lag.quantile(.9)), 0)} дн. до реестра (10–90 %). Настоящая дата собрания лежит между рекомендацией и границей по закону, поэтому реализуемая часть на h22 при точных датах собрания — **между строками K1s и K1** (на h5 — между {f(d.loc[(5, 'K1s'), 'delta_pct'])} и {f(d.loc[(5, 'K1'), 'delta_pct'])} %); сколько именно, определяет только новый источник (см. ниже). K1 по дате рекомендации — дефект PIT (толкование (133)): верхняя оценка, не результат.", "",
           "## Трудоёмкость сбора меток времени (без сети; оценка, не измерение)", "",
           f"- Календарь репозитория: годных событий 2017–2025 — **{inv['n']}** (в своде всех строк сверки и 2022+ — {int(inv['per']['svod_all'].sum())}); без даты рекомендации — {inv['n_bez_ann']}. Строк сверки двух источников — {inv['n_sverka']}.",
           f"- Метки времени, которые **есть**: дата реестра (`record_date`, все события); дата рекомендации СД (`announce_pit` = более поздняя из двух найденных, у {inv['n'] - inv['n_bez_ann']} событий; разрыв реестр − рекомендация: медиана {f(float(lag.median()), 0)} дн., 10–90 % {f(float(lag.quantile(.1)), 0)}–{f(float(lag.quantile(.9)), 0)} дн.); `last_cum` — вычисляется по календарю; источник — типы по сверке: " + "; ".join(f"{k} — {v}" for k, v in inv["tip"].items()) + ".",
           f"- Метки, которых **нет**: дата общего собрания (утверждение суммы и реестра; в примечаниях сверки упоминание собрания у {inv['note']} строк из {inv['n_sverka']}, структурированного поля нет); момент публикации решения (дата и время сообщения, а не заседания); перенос или изменение реестра и суммы как отдельные версии (Д3); дата и время первой публикации рекомендации (нынешняя дата — по агрегатору или сообщению, не обязательно первичному).",
           "- Для строгого PIT на h5 нужно: дата собрания + дата публикации решения; на h22 — то же (утверждение за ≥ 22 сессии до гэпа возможно только при собрании за ≈ 1,5 месяца до реестра; именно это покажет настоящая дата). Рекомендация без собрания — для денег недостаточна (сумму утверждает собрание).",
           "- Типы первичных источников (только названия, в сеть не ходили): сообщения о существенных фактах эмитента на ленте раскрытия (e-disclosure, агентство Интерфакс-ЦРКИ / СКРИН); сайт эмитента — раздел «Дивиденды», пресс-релизы, протоколы и итоги голосования собрания; сообщения Московской биржи о корпоративных действиях; устав и годовой отчёт (график собрания) — для проверки календаря. Агрегаторы (dohod, investmint, investfuture, smart-lab) — вторые источники, независимыми друг другу не считаются (Д8).",
           "", "| способ | минут на событие | часов на события | разово, часов | всего, часов |", "|---|---|---|---|---|"]
    for k, (a, b) in MIN_PER_EVENT.items():
        lo, hi = inv["n"] * a / 60 + FIXED_H[k], inv["n"] * b / 60 + FIXED_H[k]
        md.append(f"| {k} | {a}–{b} | {f(inv['n'] * a / 60, 0)}–{f(inv['n'] * b / 60, 0)} | {FIXED_H[k]} | **{f(lo, 0)}–{f(hi, 0)}** |")
    md += ["", "Состав минут: найти дату собрания и дату публикации решения у первичного источника, второй независимый источник по Д8, выписка с датами и ссылкой; в полуавтоматическом режиме сборщик по реестру источников даёт кандидатов, человек проверяет 100 % строк с расхождением и выборочно остальные. Оценка — для календаря из этого репозитория (годные события, без новых выплат); сбор для 2022+ дороже (нет готовой сверки двух источников). Выносится отдельным вопросом класса A (толкование (137) п. 3)."]
    return md


def trud_csv(inv: dict) -> pd.DataFrame:
    p = inv["per"].reset_index().rename(columns={"index": "ticker"})
    rows = [dict(table="trud", key=r.ticker, variant="годных событий (всего / 2017–2021 / 2022–2025 / с рекомендацией)", n_rows=int(r.godna), share=np.nan, window=f"{r.godna_2017_2021}/{r.godna_2022_2025}/{r.s_rekomendaciej}") for r in p.itertuples()]
    for k, (a, b) in MIN_PER_EVENT.items():
        rows.append(dict(table="trud", key=k, variant="часов (мин–макс)", n_rows=inv["n"], share=np.nan, window=f"{inv['n'] * a / 60 + FIXED_H[k]:.1f}-{inv['n'] * b / 60 + FIXED_H[k]:.1f}"))
    return pd.DataFrame(rows)


def main(argv: list) -> int:
    flags = {"--write", "--check"}
    if len(argv) != 1 or argv[0] not in flags:
        print("флаг: --write или --check")
        return 2
    b = build()
    if argv[0] == "--write":
        for n, t in b.items():
            (OUT / n).write_text(t, encoding="utf-8")
        print("записано:", ", ".join(b))
        return 0
    bad = [n for n, t in b.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    print("СОВПАДАЕТ" if not bad else f"РАСХОДИТСЯ: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

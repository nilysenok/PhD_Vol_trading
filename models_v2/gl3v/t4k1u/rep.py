"""П3-K1U: счёт и отчёт устойчивости K1s — `K1S_UST.md`, `K1S_UST.csv` в `docs/otchety/gl3v/T4/K1/`.

  python3 -W ignore -m models_v2.gl3v.t4k1u.rep --write   сторож (все 36 пар зарегистрированы, результатов нет) → счёт → файлы → результаты в реестр
  python3 -W ignore -m models_v2.gl3v.t4k1u.rep --check   только чтение: пересчёт равен файлам и результатам реестра; ничего не пишет

Решения — по dev (h1 основной; h5 справочный, решений нет); full — просмотр. Модели не переобучаются; данные ≥ 2026-03-02 не читаются."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import fixrel, reestr, stats
from models_v2.gl3v.stat import series as SR
from models_v2.gl3v.t4k1u import calc as C, data as D, plc as PL, reg as RG, spec as S

OUT = reestr.ROOT / "docs/otchety/gl3v/T4/K1"
FAMS = ("A",) + tuple("B." + m for m in S.MODELS)
NAME = {"HARJ": "HAR-J", "XGB": "XGBoost", "LGBM": "LightGBM"}


class Refusal(Exception):
    pass


def guard(path=reestr.REESTR) -> None:
    got = RG.own_pairs(path)
    want = {(i, str(h)) for i, h in S.all_registered()}
    if got != want:
        raise Refusal(f"регистрация K1U не полна: нет {sorted(want - got)[:3]}, лишнее {sorted(got - want)[:3]}")
    if any(r["kind"] == "res" and r["id"].startswith(S.PREFIX) for r in reestr.read(path)):
        raise Refusal("результаты T4K1U* уже записаны: перезапись запрещена")


def _row(h, window, fam, var, item, **kw) -> dict:
    return dict(h=h, window=window, family=fam, variant=var, item=item, delta_pct=np.nan, p_dm=np.nan, T=np.nan, n_rows=np.nan, value=np.nan) | kw


def placebo(d: dict, years) -> tuple:
    """Плацебо над слоем K1s (семейство A): Δ при сдвигах k и при R перестановках внутри бумага × год; один генератор, seed `S.SEED`."""
    key, y = d["key"], d["key"]["y"].to_numpy(float)
    base = np.exp(d["lb0"])
    q0 = C.loss(y, [base], 0.0)
    code = pd.factorize(key["ticker"])[0]
    yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
    delta = lambda g2: C.fast_delta(C.loss(y, [base], g2), q0, code, yr, years, 17)  # noqa: E731
    fact = delta(d["g2"])
    sh, lost = {}, {}
    for k in S.SHIFTS:
        g, lost[k] = C.place_shift(d["g2"], d["ix"], d["cal_t"], k)
        sh[k] = delta(g)
    rng = np.random.default_rng(S.SEED)
    pm = [delta(C.place_perm(d["g2"], d["ix"], rng)) for _ in range(S.R_PERM)]
    return fact, sh, lost, pm


def compute() -> dict:
    """Пересчёт под манифестом выпуска регистрации (R13, архив `RG.FIX_REL`), не под живым `FIX_h*.json`: ряды самостоятельных моделей — «точные» версии своего выпуска (класс № 178/215/222)."""
    with SR.use_snapshot(fixrel.snapshot(RG.FIX_REL, release=13)):
        return _compute()


def _compute() -> dict:
    rows, info, res = [], {}, {}
    strong = {h: D.strongest(D.load(h, "dev")) for h in S.HS}
    for h in S.HS:
        for window, scope in (("dev", "dev"), ("full", "full")):
            d = D.load(h, scope)
            T = D.pair_tables(d)
            ys = S.DEV_YEARS if scope == "dev" else S.FULL_YEARS
            info[(h, window)] = dict(n_rows=d["n_rows"], n_events=d["n_events"], strongest=strong[h])
            for fam in FAMS:
                L = T[fam]
                b0, r1, r2, r3, r4 = C.stats(L, h), C.v1(L, h), C.v2(L, h), C.v3(L, ys), C.v4(L, ys)
                rows.append(_row(h, window, fam, 0, "база: все даты", delta_pct=b0["delta"], p_dm=b0["p"], T=b0["T"], n_rows=b0["n_rows"]))
                rows.append(_row(h, window, fam, 1, "без пяти дат", delta_pct=r1["delta"], p_dm=r1["p"], T=r1["T"], n_rows=r1["n_rows"], value=r1["n_dropped"]))
                rows.append(_row(h, window, fam, 2, "без d = 2022-02-22" + ("" if r2["in_window"] else " (даты нет в окне)"), delta_pct=r2["delta"], p_dm=r2["p"], T=r2["T"], n_rows=r2["n_rows"]))
                rows.append(_row(h, window, fam, 3, "бумаг с Δ ≥ 0 из 17", value=r3["n_ge0"], delta_pct=r3["loto_min"]))
                for t, v in r3["per"].items():
                    rows.append(_row(h, window, fam, 3, f"бумага {t}", delta_pct=v, value=r3["loto"][t]))
                rows.append(_row(h, window, fam, 4, "лет с Δ > 0", value=r4["n_pos"], delta_pct=r4["loyo_min"]))
                for y, v in r4["per"].items():
                    rows.append(_row(h, window, fam, 4, f"год {y}", delta_pct=v, value=r4["loyo"][y]))
                res[(h, window, fam)] = dict(base=b0, v1=r1, v2=r2, v3=r3, v4=r4)
            fact, sh, lost, pm = placebo(d, ys)
            res[(h, window, "plc")] = dict(fact=fact, shift=sh, lost=lost, perm=pm, summary=C.placebo_summary(sh, pm, fact), perm2=PL.perm_deltas(d, ys))   # perm2 — отступление 1 (Ж-331), R = 10 000
            rows.append(_row(h, window, "A", 5, "факт", delta_pct=fact))
            rows += [_row(h, window, "A", 5, f"сдвиг k = {k}", delta_pct=v, value=lost[k]) for k, v in sh.items()]
            rows.append(_row(h, window, "A", 6, f"перестановки: p, среднее Δ, макс Δ (R = {S.R_PERM})", delta_pct=float(np.mean(pm)), value=res[(h, window, "plc")]["summary"]["p_perm"], p_dm=float(np.max(pm))))
            if h == 1 and window == "full":
                Lb = T["B.LGBM"]
                Dd = ((Lb["b"] - Lb["a"]) / (17 * Lb.groupby("ticker")["a"].transform("size"))).groupby(Lb["date"]).sum().sort_values(ascending=False)
                info["top5_recomputed"] = tuple(pd.Timestamp(x) for x in Dd.index[:5])
    out = dict(rows=rows, res=res, info=info, strong=strong)
    out["rule"] = {h: rule(out, h) for h in S.HS}
    add_holm(out)
    out["v2"] = {h: versions(out, h) for h in S.HS}
    return out


def holm_plc(O: dict, h: int, window: str, p_perm: float) -> tuple:
    """Холм (m = 36) по семейству проверок (а), (д) (+ вариант 2 на full) с заданным p перестановки: ({(семейство, вариант): p Холма}, p Холма перестановки)."""
    ks = [(f, 1) for f in FAMS] + ([(f, 2) for f in FAMS] if window == "full" else [])
    ps = [O["res"][(h, window, f)]["v" + str(v)]["p"] for f, v in ks] + [p_perm]
    adj = PL.holm36(ps)
    return {k: float(a) for k, a in zip(ks, adj[:-1])}, float(adj[-1])


def verdicts(O: dict, h: int, p_perm: float) -> dict:
    """Вердикт dev при заданном p перестановки: по сырым p (карточка) и по Холму (m = 36: (а) p Холма < 0,10, (д) p Холма < 0,05)."""
    R, st = O["res"], O["strong"][h]
    main = ("A", "B." + st)
    hv, hp = holm_plc(O, h, "dev", p_perm)
    shift_ok = R[(h, "dev", "plc")]["summary"]["shift_ok"]
    c = all(R[(h, "dev", f)]["v3"]["n_ge0"] >= S.N_TICK_MIN for f in main)
    g = all(R[(h, "dev", f)]["v4"]["n_pos"] >= S.N_YEARS_MIN for f in main)
    a_raw = C.rule_a([R[(h, "dev", f)]["v1"] for f in main])
    a_holm = all(R[(h, "dev", f)]["v1"]["delta"] > 0 and hv[(f, 1)] < S.P_A for f in main)
    d_raw, d_holm = bool(shift_ok and p_perm < S.P_PLACEBO), bool(shift_ok and hp < S.P_PLACEBO)
    return dict(p_perm=p_perm, p_holm=hp, raw=dict(a=a_raw, c=c, g=g, d=d_raw, verdict=C.decide(a_raw, c, g, d_raw)), holm=dict(a=a_holm, c=c, g=g, d=d_holm, verdict=C.decide(a_holm, c, g, d_holm)))


def versions(O: dict, h: int) -> dict:
    """Обе версии плацебо-перестановки: R = 200 (карточка, зерно 20261201) и R = 10 000 (отступление 1, зерно 20261202). Параметры сверяются (`plc.params_ok`)."""
    PL.params_ok(PL.R_PERM2, PL.SEED2)
    out = {}
    for window in ("dev", "full"):
        x = O["res"][(h, window, "plc")]
        p2 = C.p_perm(x["perm2"], x["fact"])
        hv, hp = holm_plc(O, h, window, p2)
        out[window] = dict(p_perm2=p2, p_holm2=hp, mean2=float(np.mean(x["perm2"])), max2=float(np.max(x["perm2"])), n_ge2=int((x["perm2"] >= x["fact"]).sum()), holm_v=hv)
    out["r200"] = verdicts(O, h, O["res"][(h, "dev", "plc")]["summary"]["p_perm"])
    out["r10k"] = verdicts(O, h, out["dev"]["p_perm2"])
    return out


def _ok(r, strict_p=True) -> bool:
    return r["delta"] > 0 and r["p"] < S.P_A


def rule(O: dict, h: int, fams=None, window: str = "dev") -> dict:
    """Правило карточки (разд. 3) по dev. Главная версия (Т2): у A и у B против сильнейшей; версии «только A» и «B против каждой модели» — рядом."""
    st = O["strong"][h]
    main = ("A", "B." + st) if fams is None else tuple(fams)
    R = O["res"]
    a = C.rule_a([R[(h, window, f)]["v1"] for f in main])
    b = all(_ok(R[(h, "full", f)]["v2"]) for f in main)                           # (б): просмотр на full, в решение не входит
    c = all(R[(h, window, f)]["v3"]["n_ge0"] >= S.N_TICK_MIN for f in main)
    g = all(R[(h, window, f)]["v4"]["n_pos"] >= S.N_YEARS_MIN for f in main)
    dd = R[(h, window, "plc")]["summary"]["ok"]
    return dict(a=a, b=b, c=c, g=g, d=dd, verdict=C.decide(a, c, g, dd), fams=main)


def add_holm(O: dict) -> None:
    """Холм по семейству проверок (а), (д) (+ вариант 2 full): m = число регистрируемых пар (карточка)."""
    m = S.n_pairs()
    for h in S.HS:
        for window in ("dev", "full"):
            ks = [(f, 1) for f in FAMS] + ([(f, 2) for f in FAMS] if window == "full" else [])
            ps = [O["res"][(h, window, f)]["v" + str(v)]["p"] for f, v in ks] + [O["res"][(h, window, "plc")]["summary"]["p_perm"]]
            adj = stats.holm(np.asarray(ps, float), m)
            for (f, v), a in zip(ks, adj[:-1]):
                O["res"][(h, window, f)]["v" + str(v)]["p_holm"] = float(a)
            O["res"][(h, window, "plc")]["summary"]["p_holm"] = float(adj[-1])


def results(O: dict) -> dict:
    """id пары -> число для реестра (значение по `spec.VALUE_OF`)."""
    out = {}
    for h in S.HS:
        R = O["res"]
        for fam in FAMS:
            v = [R[(h, "dev", fam)][k] for k in ("v1", "v2", "v3", "v4")]
            vals = {1: v[0]["delta"], 2: R[(h, "full", fam)]["v2"]["delta"], 3: v[2]["n_ge0"], 4: v[3]["n_pos"]}
            for n, x in vals.items():
                out[S.pid(h, f"{fam}.v{n}")] = float(x)
        s = R[(h, "dev", "plc")]["summary"]
        out[S.pid(h, "A.v5")], out[S.pid(h, "A.v6")] = float(s["max_shift"]), float(s["p_perm"])
    return out


def f(x, n=2) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}".replace(".", ",")


def yn(x) -> str:
    return "да" if x else "нет"


def extra_rows(O: dict) -> list:
    """Строки CSV отступления 1: R = 10 000 (значение — p перестановки; Δ — среднее; p_dm — максимум Δ, как в строке R = 200) и p Холма (m = 36)."""
    out = []
    for h in S.HS:
        for w in ("dev", "full"):
            v, x = O["v2"][h][w], O["res"][(h, w, "plc")]
            out.append(_row(h, w, "A", 6, f"отступление 1: перестановки R = {PL.R_PERM2}, зерно {PL.SEED2}: p, среднее Δ, макс Δ", delta_pct=v["mean2"], value=v["p_perm2"], p_dm=v["max2"]))
            out.append(_row(h, w, "A", 6, f"отступление 1: p Холма (m = 36) перестановок R = {PL.R_PERM2}", value=v["p_holm2"]))
            out.append(_row(h, w, "A", 6, f"отступление 1: перестановок с Δ ≥ факта из {PL.R_PERM2}", delta_pct=x["fact"], value=v["n_ge2"]))
    return out


def section7(O: dict) -> list:
    md = ["", "## 7. Отступление от предрегистрации 1 (Ж-331): плацебо-перестановка, обе версии", "",
          f"- ↺ **Отступление от предрегистрации 1.** Причина — ошибка дирижёра в карточке: при R = 200 наименьшее p перестановок 1/201 ≈ 0,005, с поправкой Холма на m = 36 это 0,179 > 0,05, условие (д) невыполнимо при любом результате. Новые параметры: R = {PL.R_PERM2}, зерно {PL.SEED2} (записаны до счёта, `K1S_UST_CARD.md` разд. 3а, коммит `50257d27`). Не менялись: формула p = (1 + #{{Δ_плацебо ≥ Δ_факт}}) / (R + 1), способ (внутри «бумага × год»), Холм на m = 36, порог 0,05, регистрация (36 пар, новых нет). Откат — решение владельца.",
          "- Версия R = 200 (зерно 20261201) — прежняя, остаётся в разд. 1–6 и в реестре. Версия R = 10 000 — только в этом разделе и в CSV (строки «отступление 1»). Решения — по dev; full — просмотр; h5 — справочно.",
          "- Вердикт «по Холму»: (а) p Холма < 0,10 и (д) p Холма < 0,05 по семейству проверок (а), (д) с m = 36; (б), (в), (г) как в карточке. Вердикт «по сырым p» — карточка буквально.", "",
          "| h | окно | версия | R | зерно | Δ факт, % | среднее Δ перестановок, % | макс Δ перестановок, % | перестановок с Δ ≥ факта | p перестановки | p Холма (m = 36) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        for w in ("dev", "full"):
            x, v = O["res"][(h, w, "plc")], O["v2"][h][w]
            s = x["summary"]
            md.append(f"| {h} | {w} | прежняя | {S.R_PERM} | {S.SEED} | {f(x['fact'])} | {f(float(np.mean(x['perm'])))} | {f(float(np.max(x['perm'])))} | {int((np.asarray(x['perm']) >= x['fact']).sum())} | {s['p_perm']:.5f} | {s['p_holm']:.4f} |")
            md.append(f"| {h} | {w} | **отступление 1** | {PL.R_PERM2} | {PL.SEED2} | {f(x['fact'])} | {f(v['mean2'])} | {f(v['max2'])} | {v['n_ge2']} | {v['p_perm2']:.5f} | {v['p_holm2']:.4f} |")
    md += ["", "Вердикт на dev (правило карточки, разд. 3):", "", "| h | версия | p перестановки | (а) | (в) | (г) | (д) | вердикт по сырым p | (а) по Холму | (д) по Холму | вердикт по Холму |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        for lab, k in (("R = 200 (прежняя)", "r200"), ("R = 10 000 — отступление от предрегистрации 1", "r10k")):
            v = O["v2"][h][k]
            r, q = v["raw"], v["holm"]
            md.append(f"| {h}{' (основной)' if h == 1 else ' (справочно)'} | {lab} | {v['p_perm']:.5f} | {yn(r['a'])} | {yn(r['c'])} | {yn(r['g'])} | {yn(r['d'])} | **{r['verdict']}** | {yn(q['a'])} | {yn(q['d'])} | **{q['verdict']}** |")
    md += ["", "Новый вердикт h1 — с пометкой «отступление от предрегистрации 1». Холм в обеих версиях — m = 36, порог 0,05; p перестановок при R = 10 000 не меньше 1/10 001 (≈ 0,0001).", ""]
    return md


def section8(O: dict) -> list:
    """Справочно (Ж-331), не для вердикта: эффект сигнала h1 на full без всех пяти главных дат — семейство A и семейство B против каждой модели."""
    md = ["## 8. Справочно, не для вердикта (Ж-331): сигнал h1 на full без всех пяти главных дат", "",
          "Пять дат — список `TOP5` (разд. «Отступления», Т1), записан до счёта; убираются все строки этих d-дат по всем бумагам. Full 2017–2025 — просмотр. p Холма — из разд. 2 (m = 36).", "",
          "| семейство | Δ на full, % | Δ без пяти дат, % | p | p Холма | удалено строк (дата × бумага) |", "|---|---|---|---|---|---|"]
    for fam in FAMS:
        x = O["res"][(1, "full", fam)]
        lab = "A: гибрид + K1s против гибрида" if fam == "A" else f"B: гибрид + K1s против {NAME[fam[2:]]} + K1s"
        md.append(f"| {lab} | {f(x['base']['delta'])} | {f(x['v1']['delta'])} | {x['v1']['p']:.2e} | {x['v1'].get('p_holm', float('nan')):.2e} | {x['v1']['n_dropped']} |")
    md += ["", f"Эффект сигнала без пяти дат: {'положителен во всех четырёх строках' if all(O['res'][(1, 'full', fm)]['v1']['delta'] > 0 for fm in FAMS) else 'не во всех строках положителен'}.", ""]
    return md


def build(O: dict) -> dict:
    R, info, rl = O["res"], O["info"], O["rule"]
    md = ["# K1S_UST — устойчивость K1s (лист П3; Ж-326, Ж-328, Ж-330 п. 3)", "",
          "Правила записаны до счёта в `K1S_UST_CARD.md` (не менялись); 36 пар `T4K1U*` зарегистрированы в `REESTR.csv` до счёта. Модели не переобучались: слой K1s поверх записанных рядов выпуска (точные версии FIX).",
          "Статус: **исследовательская, разработка**. h1 — основной (решения по dev), h5 — справочный по Ж-328 (решений нет; порог «100 строк» не менялся). Full 2017–2025 — просмотр. 2026 закрыт. Δ — улучшение М17, % (плюс — первое лучше); p — DM (STAT_CARD), одностороннее.", ""]
    md += ["## Отступления от задания и толкования (до выводов)", "",
           "- ↺ **Т1.** Пять главных дат — d-даты из `VERIFY_K1S.md` разд. 5 (семейство B, full, LightGBM): " + ", ".join(str(x.date()) for x in S.TOP5) + ". Записаны до счёта, не пересчитывались. Для h5 использован тот же список (не пересчитывался). На dev из них лежит одна дата (2020-03-06).",
           "- ↺ **Т2.** Правила (а), (в), (г) требуют выполнения у A и у B против сильнейшей самостоятельной (по М17 dev без K1s); (д) — у A. Версии «только A» и «B против каждой модели» — в разд. 3.",
           "- ↺ **Т3.** Перестановка «внутри бумага × год»: событие кладётся в случайную строку той же бумаги и того же года t⁺, g — исходного события, R = 200, seed 20261201 (один генератор, порядок событий по строкам); версия R = 10 000, зерно 20261202 — отступление от предрегистрации 1 (разд. 7).",
           "- ↺ **Т4.** Плацебо со сдвигом: g² исходной строки слоя кладётся на строку той же бумаги со сдвигом k сессий её календаря; условие `announce_pit ≤ d` в плацебо не применяется; событие за краем календаря или без строки ключа потеряно (число — в CSV).",
           "- ↺ **Т5.** Решения — по сырым p порогов карточки; p Холма (m = 36 — число регистрируемых пар) показан рядом. Вариант 2 (22.02.2022) на dev не отличается от базы, решает только на full и идёт с пометкой «просмотр».",
           f"- Список пяти дат пересчитан **после** счёта как контроль (в счёте не используется): {', '.join(str(x.date()) for x in info['top5_recomputed'])}; "
           + ("совпадает с записанным." if set(info["top5_recomputed"]) == set(S.TOP5) else "**не совпадает** с записанным (записанный применялся)."), ""]
    md += ["## 1. Вердикт по правилу (dev)", "", "| h | (а) без 5 дат | (б) без 22.02.2022, full, просмотр | (в) бумаг ≥ 12 из 17 | (г) лет > 0 ≥ 4 из 5 | (д) плацебо | вердикт |", "|---|---|---|---|---|---|---|"]
    for h in S.HS:
        r = rl[h]
        md.append(f"| {h}{' (основной)' if h == 1 else ' (справочно)'} | {yn(r['a'])} | {yn(r['b'])} | {yn(r['c'])} | {yn(r['g'])} | {yn(r['d'])} | **{r['verdict']}**{'' if h == 1 else ' (справочно)'} |")
    md += ["", f"Сильнейшая самостоятельная по dev: h1 — {NAME[O['strong'][1]]}, h5 — {NAME[O['strong'][5]]}. Строк слоя (t⁺ = гэп): " + "; ".join(f"h{h} {w} {info[(h, w)]['n_rows']}" for h in S.HS for w in ("dev", "full")) + ".", ""]
    md += ["## 2. Варианты 1–2: без пяти дат, без 22.02.2022", "", "| h | окно | семейство | Δ база, % | p база | Δ без 5 дат, % | p | p Холма | Δ без 22.02.2022, % | p | p Холма |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        for w in ("dev", "full"):
            for fam in FAMS:
                x = R[(h, w, fam)]
                lab = "A" if fam == "A" else "B " + NAME[fam[2:]]
                v2 = f"{f(x['v2']['delta'])} | {x['v2']['p']:.2e} | {x['v2'].get('p_holm', float('nan')):.2e}" if w == "full" else "— | — | —"
                md.append(f"| {h} | {w} | {lab} | {f(x['base']['delta'])} | {x['base']['p']:.2e} | {f(x['v1']['delta'])} | {x['v1']['p']:.2e} | {x['v1'].get('p_holm', float('nan')):.2e} | {v2} |")
    md += ["", "Холм по семейству проверок (а), (д), при full — и вариант 2; m = 36 (число регистрируемых пар, карточка). p Холма семейства B — строки «B …» таблицы.", ""]
    md += ["## 3. Варианты правила (чувствительность к толкованию Т2), dev", "", "| h | версия | (а) | (в) | (г) | (д) | вердикт |", "|---|---|---|---|---|---|---|"]
    for h in S.HS:
        for lab, fams in [("главная: A и B против сильнейшей", None), ("только A", ("A",))] + [(f"A и B против {NAME[m]}", ("A", "B." + m)) for m in S.MODELS] + [("A и B против каждой из трёх", FAMS)]:
            r = rule(O, h, fams)
            md.append(f"| {h} | {lab} | {yn(r['a'])} | {yn(r['c'])} | {yn(r['g'])} | {yn(r['d'])} | {r['verdict']} |")
    md += ["", "## 4. Вариант 3: по бумагам (dev)", "", "| h | семейство | бумаг с Δ ≥ 0 | худшая бумага, Δ % | Δ без худшей (LOTO min), % | LOTO max, % |", "|---|---|---|---|---|---|"]
    for h in S.HS:
        for fam in FAMS:
            x = R[(h, "dev", fam)]["v3"]
            wt = min(x["per"], key=x["per"].get)
            md.append(f"| {h} | {'A' if fam == 'A' else 'B ' + NAME[fam[2:]]} | {x['n_ge0']} из {x['n']} | {wt} {f(x['per'][wt])} | {f(x['loto_min'])} | {f(x['loto_max'])} |")
    md += ["", "Δ по каждой бумаге и full — в CSV (`variant = 3`, `item = бумага …`, столбец `value` — Δ без этой бумаги).", "", "## 5. Вариант 4: по годам", "", "| h | окно | семейство | Δ по годам, % | лет с Δ > 0 | LOYO min, % |", "|---|---|---|---|---|---|"]
    for h in S.HS:
        for w in ("dev", "full"):
            for fam in FAMS:
                x = R[(h, w, fam)]["v4"]
                md.append(f"| {h} | {w} | {'A' if fam == 'A' else 'B ' + NAME[fam[2:]]} | " + "; ".join(f"{y}: {f(v)}" for y, v in x["per"].items()) + f" | {x['n_pos']} из {x['n']} | {f(x['loyo_min'])} |")
    md += ["", "## 6. Варианты 5–6: плацебо (семейство A)", "", "| h | окно | Δ факт, % | " + " | ".join(f"k = {k}" for k in S.SHIFTS) + " | макс Δ сдвигов | ≤ ½ факта | p перестановки (R = 200) | p Холма | среднее Δ перестановок, % | макс Δ перестановок, % |", "|" + "---|" * (9 + len(S.SHIFTS))]
    for h in S.HS:
        for w in ("dev", "full"):
            x = R[(h, w, "plc")]
            s = x["summary"]
            md.append(f"| {h} | {w} | {f(x['fact'])} | " + " | ".join(f(x["shift"][k]) for k in S.SHIFTS) + f" | {f(s['max_shift'])} | {yn(s['shift_ok'])} | {s['p_perm']:.4f} | {s['p_holm']:.3f} | {f(float(np.mean(x['perm'])))} | {f(float(np.max(x['perm'])))} |")
    md += ["", "Сдвиги ±1…±4 не берутся (перекрытие с окном цели и соседними сессиями события); сдвиг 0 — это факт. Мутанты тестов: `tests/test_gl3v_t4k1u_*.py`.", ""]
    md += section7(O) + section8(O)
    df = pd.DataFrame(O["rows"] + extra_rows(O))
    return {"K1S_UST.md": "\n".join(md) + "\n", "K1S_UST.csv": df.to_csv(index=False, float_format="%.10g")}


def write(path=reestr.REESTR) -> dict:
    guard(path)
    O = compute()
    files = build(O)
    for n, t in files.items():
        p = OUT / n
        if p.exists() and p.read_text(encoding="utf-8") != t:
            raise Refusal(f"{n}: перезапись иным содержимым запрещена")
        p.write_text(t, encoding="utf-8")
    for i, v in results(O).items():
        h = int(i[len(S.PREFIX):].split(".", 1)[0])
        reestr.record(i, v, path, h=h)
    return O


def result_gaps(O: dict, path=reestr.REESTR) -> list:
    res = {(r["id"], r["h"]): r["qlike_dev"] for r in reestr.read(path) if r["kind"] == "res" and r["id"].startswith(S.PREFIX)}
    bad = []
    for i, v in results(O).items():
        h = i[len(S.PREFIX):].split(".", 1)[0]
        if res.get((i, h)) != repr(float(v)):
            bad.append(f"{i}: результат реестра {res.get((i, h))} ≠ пересчёт {float(v)!r}")
    return bad


def rewrite(path=reestr.REESTR, out=None) -> dict:
    """Отступление 1 (Ж-331): единственный разрешённый случай перезаписи — добавление разд. 7–8 и строк CSV в уже записанные файлы.
    Условия: пары и результаты реестра на месте и равны пересчёту (реестр не меняется); в файле ещё нет разд. 7; прежний текст до разд. 7 новым не изменён, кроме строки Т3."""
    out = OUT if out is None else out
    O = compute()
    bad = RG.check(path) + result_gaps(O, path)
    if bad:
        raise Refusal("перезапись отказана: " + "; ".join(bad))
    for n, t in build(O).items():
        p = out / n
        old = p.read_text(encoding="utf-8") if p.exists() else ""
        if "## 7. Отступление" in old and old != t:
            raise Refusal(f"{n}: разд. 7 уже записан, перезапись иным содержимым запрещена")
        p.write_text(t, encoding="utf-8")
    return O


def check(path=reestr.REESTR) -> list:
    """Только чтение: файлы равны пересчёту; результаты реестра равны пересчёту; пары на месте."""
    bad = RG.check(path)
    O = compute()
    for n, t in build(O).items():
        p = OUT / n
        if not p.exists() or p.read_text(encoding="utf-8") != t:
            bad.append(f"{n}: расходится с пересчётом")
    return bad + result_gaps(O, path)


def main(a: list):
    if len(a) != 1 or a[0] not in ("--write", "--check", "--rewrite-otstuplenie1"):
        raise SystemExit("нужен ровно один из --write, --check, --rewrite-otstuplenie1; иное — отказ без записи")
    if a[0] == "--rewrite-otstuplenie1":
        O = rewrite()
        print({h: (O["v2"][h]["r200"]["holm"]["verdict"], O["v2"][h]["r10k"]["holm"]["verdict"]) for h in S.HS})
        return
    if a[0] == "--write":
        O = write()
        print({h: O["rule"][h]["verdict"] for h in S.HS})
        return
    bad = check()
    print("РАСХОДИТСЯ: " + "; ".join(bad) if bad else "сверка ок")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])

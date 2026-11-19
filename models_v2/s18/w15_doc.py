"""W15 (Ж-300; `W15_STAT_PLAN.md` разд. 8, 11): краткая таблица `W15_SHORT.csv`, `W15_REPORT.md` — ТОЛЬКО из таблиц `W15_MAIN/BOUND/YEARS.csv`, `ADMIT.json` и ключей; числа руками не вписываются (№ 151).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
- `W15_SHORT.csv` (`w15-short-1`): 10 строк-вариантов 01–10, колонки блока по порядку + статусы раздельно; ДОПИСЫВАЕТСЯ новой версией при изменении строки, прежние не стираются (разд. 8а, мутация «статус перезаписан»).
- Без расчёта (07; команда без ключа `S.W15.<ID>.eval`) — числа пустые, причина в «статус».
- `scan(text)`: сканер запретов разд. 11 без учёта регистра (№ 187).
CLI: `python3 -m models_v2.s18.w15_doc --write | --check`; `--check` только читает (хэши выходов, CHECKPOINT, ALL_TRIALS до и после)."""
from __future__ import annotations

import io
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w15_eval as E

SHORT_V, SHARE_THR, SHORT_ID = "w15-short-1", 0.40, "W15_SHORT.csv"
COLS = ("variant", "status", "active_dates", "b8", "share", "qlike", "d_w9_pct", "add_K2", "add_K3", "d_harq_pct", "vs_control", "p_adj_u1n")
STAT = ("st_numeric_3_4_5", "st_admit", "st_signif_nominal_05", "st_signif_search_05", "st_bound_sim_3_4_5", "st_bound_search_3_4_5", "st_new_dates", "st_independent")
ALLC = ("version", "written_at") + COLS + STAT
FORBID = ("замена s-rck", "замена w9-u1n", "замена w11-s1ca", "рекорд", "новый метод", "строгий факторный эксперимент", "подтверждено на новых данных")


def scan(text: str) -> list:
    t = text.lower()
    return [w for w in FORBID if w in t]


def parse(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), comment="#")


def parse_short(text: str) -> list:
    return pd.read_csv(io.StringIO(text), comment="#", dtype=str, keep_default_na=False).to_dict("records")


def _f(v, d=4) -> str:
    return "" if v is None or v != v else ("%+." + str(d) + "f") % v


def _yn(v) -> str:
    return "да" if bool(v) else "нет"


def admit_fields(x: str, main: str, ps: C.Paths):
    p = ps.team_rep(x) / "ADMIT.json"
    if not p.exists():
        return None, "", ""
    a, suf = json.loads(p.read_text(encoding="utf-8")), main.replace("W15-", "").lower()
    res = a.get("result", {})
    nul = next((v for k, v in res.items() if k.lower().startswith("null_") and k.lower().endswith(suf)), {})     # регистр ключей разный (null_TW1, null_wdr1)
    sh = ["%s %.3f" % (k.split("_")[0], v.get("share_oracle", v.get("share"))) for k, v in res.items() if k.split("_")[0] in ("eff", "effe", "prop") and k.lower().endswith(suf) and isinstance(v, dict) and ("share" in v or "share_oracle" in v)]
    b8 = "%.3f / %.3f" % (nul["b8"], nul["mean_all"]) if "b8" in nul else ""
    if a.get("admitted") and res and not (b8 and sh):         # результат есть, но формат не распознан — не пустая ячейка молча
        raise SystemExit("%s: допуск пройден, но в ADMIT.json не распознаны B8 / доля (формат) — запись отказана" % x)
    return bool(a.get("admitted")), b8, "; ".join(sh) + (" (порог %.2f)" % SHARE_THR if sh else "")


def verified(x: str, ps: C.Paths) -> str:
    """Статус независимой проверки — только из реестра `VERIFY_STATUS.csv` (team,verdict,files,note; шапка `#`; последняя строка команды действует).
    Команды нет — «не проводилась»; файл из `files` («; ») не существует — отказ до записи."""
    reg = ps.rep / "VERIFY_STATUS.csv"
    rows = pd.read_csv(reg, comment="#", dtype=str, keep_default_na=False).to_dict("records") if reg.exists() else []     # нет реестра — ни одной проверки
    last = {r["team"].strip(): r for r in rows}
    r = last.get(x)
    if r is None:
        return "не проводилась"
    miss = [f.strip() for f in r["files"].split(";") if f.strip() and not (ps.rep / f.strip()).exists()]
    if miss:
        raise SystemExit("%s: файлы проверки %s из VERIFY_STATUS.csv не найдены — запись отказана" % (x, miss))
    return "проверено независимо: " + r["verdict"].strip()


def _row_of(m: pd.DataFrame, x: str, hid: str):
    r = m[(m["team"] == x) & (m["hypothesis"] == hid)]
    return r.iloc[0] if len(r) else None


def short_rows(m: pd.DataFrame, b: pd.DataFrame, ps: C.Paths) -> list:
    cp, out, have = C.read_cp(ps.ckpt), [], set(b["team"])
    for num, x, name in E.VARIANTS:
        v = "%s %s" % (num, ("W15-" + x) if x else name)
        r = dict.fromkeys(COLS + STAT, "")
        r["variant"] = v
        adm = admit_fields(x, "W15-" + x + "1", ps) if x else (None, "", "")
        if x is None:
            r["status"] = "закрыт без расчёта: нужного архива нет"
        elif x in have:
            r["status"] = "посчитано, предварительно"
            bb = b[b["team"] == x].iloc[0]
            main, ad = bb["series"], admit_fields(x, bb["series"], ps)
            u, ctl = _row_of(m, x, "H-%s:U1n" % x), _row_of(m, x, "H-%s:ctl" % x)
            hq = m[(m["team"] == x) & (m["hypothesis"] == "ref|%s|K1" % main)].iloc[0]
            r.update(active_dates=int(bb["active_dates"]), b8=ad[1], share=ad[2], qlike="%.12f" % u["qlike_h"], d_w9_pct=_f(bb["d_w9_pct"], 4),
                     add_K2="%s [%s]" % (_f(bb["A_K2"]), _f(bb["L_K2"])), add_K3="%s [%s]" % (_f(bb["A_K3"]), _f(bb["L_K3"])), d_harq_pct=_f(hq["delta_pct"], 3),
                     vs_control=("Δ %s %%; p DM %.4g; p Холма N %.4g; %s" % (_f(ctl["delta_pct"], 3), ctl["p_dm"], ctl["p_adj"], ctl["verdict"]) if ctl is not None else "см. строку 6в"), p_adj_u1n="%.4g" % u["p_adj"])
            r.update(st_numeric_3_4_5=" / ".join(_yn(bb["st_point_%d" % c]) for c in B_C), st_admit="нет файла допуска" if ad[0] is None else ("пройден" if ad[0] else "не пройден допуск"), st_independent=verified(x, ps), st_signif_nominal_05=_yn(u["nominal_05"]),
                     st_signif_search_05=_yn(u["confirmed_05"]), st_bound_sim_3_4_5=" / ".join(_yn(bb["st_sim_%d" % c]) for c in B_C),
                     st_bound_search_3_4_5=" / ".join(_yn(bb["st_search_%d" % c]) for c in B_C), st_new_dates="не проводилось")
        elif adm[0] is False:
            r["status"] = "не пройден допуск"
        else:
            r["status"] = "недостающее звено" if x == "HR" else "ещё не посчитан: нет ключа %s" % C.eval_key(x, E.WAVE)
        out.append(r)
    return out


B_C = (3, 4, 5)


def build_short(old: str | None, rows: list, now: str) -> str:
    """Дописывание: строка варианта добавляется новой версией, только если отличается от последней; прежние версии остаются."""
    prev = parse_short(old) if old else []
    last = {}
    for r in prev:
        last[r["variant"]] = dict.fromkeys(COLS + STAT, "") | r        # старые файлы без новых колонок
    kept = list(prev)
    for r in rows:
        lr = last.get(r["variant"])
        if lr is None or any(str(lr[k]) != str(r[k]) for k in COLS + STAT):
            kept.append(dict(version=int(lr["version"]) + 1 if lr else 1, written_at=now, **r))
    return pd.DataFrame(kept, columns=list(ALLC)).to_csv(index=False, lineterminator="\n")


def latest(text: str) -> dict:
    d = {}
    for r in parse_short(text):
        d[r["variant"]] = r
    return d


def _t(df: pd.DataFrame) -> str:
    if df.empty:
        return "_нет строк_\n"
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "".join("| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |\n" for r in df.itertuples(index=False))


def _main_tab(m: pd.DataFrame, block: str) -> pd.DataFrame:
    s = m[m["block"] == block]
    cols = {"team": "команда", "hypothesis": "строка", "base": "база", "delta_pct": "Δ, %", "lo90_pct": "90 % от", "hi90_pct": "90 % до", "p_dm": "p DM", "p_boot": "p бутстрапа (вторично)", "p_adj": "p скоррект.", "p_adj_method": "поправка"}
    if block == "6а":
        cols.update(p_spa_c="p SPA", verdict="вердикт")
    t = s[list(cols)].rename(columns=cols).copy()
    for c in ("Δ, %", "90 % от", "90 % до"):
        t[c] = t[c].map(lambda v: _f(v, 3))
    for c in [x for x in t.columns if x.startswith("p ")]:
        t[c] = t[c].map(lambda v: "" if v != v else "%.4g" % v)
    return t


def _bound_tab(b: pd.DataFrame, suf: str) -> pd.DataFrame:
    keys = ("A_K2", "A_K3", "A_min", "L_K2", "L_K3", "L_min", "LN_min") if not suf else ("A_min", "L_min", "LN_min")
    t = pd.DataFrame({"команда": b["team"], "ряд": b["series"]})
    for k in keys:
        t[k + (" (2197)" if suf else "")] = b[k + suf].map(lambda v: _f(v, 4))
    return t.assign(**{"ниже 3 п.п.: точка / одновр. / с поиском": [" / ".join(_yn(r["st_%s_%d" % (n, 3)]) for n in ("point", "sim", "search")) for _, r in b.iterrows()]}) if not suf else t


def _answer(m: pd.DataFrame, b: pd.DataFrame) -> list:
    out = []
    for c in B_C:
        for n, lab in (("point", "точкой"), ("sim", "одновременной 90 % границей"), ("search", "границей с учётом поиска")):
            who = [r["team"] for _, r in b.iterrows() if bool(r["st_%s_%d" % (n, c)])]
            out.append("- не менее %d п.п. к обоим бустингам, %s: %s" % (c, lab, ", ".join(who) if who else "ни один посчитанный вариант"))
    cl = []
    for _, r in b.iterrows():
        ds = []
        for k in ("K1", "W12-CL-HARQJ", "W12-CL-RGARCH"):
            sel = m[(m["team"] == r["team"]) & (m["hypothesis"] == "ref|%s|%s" % (r["series"], k))]
            if sel.empty:
                raise SystemExit("%s: нет строки ref|%s|%s в основной таблице — прямой ответ не строится, запись отказана" % (r["team"], r["series"], k))
            ds.append(sel["delta_pct"].iloc[0])
        cl.append("%s: %s" % (r["team"], "лучше классики (Δ < 0 против K1, HARQ-J, RG-аналога)" if all(d < 0 for d in ds) else "не лучше классики хотя бы против одной из трёх"))
    return out + ["- против классики: " + "; ".join(cl)] + ["- без 24.02.2022 (2197 дат): %s" % "; ".join("%s Â_min %s, L_min %s" % (r["team"], _f(r["A_min_2197"]), _f(r["L_min_2197"])) for _, r in b.iterrows())]


def report(sh: dict, m: pd.DataFrame, b: pd.DataFrame, y: pd.DataFrame, head: str) -> str:
    st = pd.DataFrame([{k: r[k] for k in ("variant", "status", "active_dates", "qlike", "d_w9_pct")} for r in sh.values()])
    yy = y[y["item"].isin(("day_2022-02-24", "no_day", "no_top_g"))][["team", "base", "item", "key", "n", "delta_pct", "contrib_pct", "p_dm", "note"]].copy()
    for c in ("delta_pct", "contrib_pct"):
        yy[c] = yy[c].map(lambda v: _f(v, 4))
    yy["p_dm"] = yy["p_dm"].map(lambda v: "" if v != v else "%.4g" % v)
    s = ["# W15 — итоговые таблицы (Ж-300)\n", "%s\n" % head, "Источник чисел — `W15_MAIN/BOUND/YEARS.csv`, `ADMIT.json`, ключи `S.W15.*`; числа руками не вписаны. «Проценты разных строк не складываются».\n",
         "## 1. Состояние вариантов 01–10\n", _t(st), "## 2. Основной блок 6а (Холм N из своего ключа, SPA)\n", _t(_main_tab(m, "6а")), "## 3. Справочные 6б (Бонферрони N; только числа)\n", _t(_main_tab(m, "6б")),
         "## 4. Межкомандные 6в\n", _t(_main_tab(m, "6в")), "## 5. Добавка к бустингам: точка, одновременная 90 % граница, с учётом поиска\n", "Уровень: " + E.CAUTION + ".\n",_t(_bound_tab(b, "")),
         "Без 24.02.2022:\n", _t(_bound_tab(b, "_2197")), "## 6. 24.02.2022, без лучших дат (описание, не тест)\n", _t(yy),
         "## 7. Статусы раздельно\n", _t(pd.DataFrame([{k: r[k] for k in ("variant",) + STAT} for r in sh.values()])), "## 8. Прямой ответ (механически из таблиц)\n", "\n".join(_answer(m, b)) + "\n"]
    return "\n".join(s)


def build_all(ps: C.Paths | None = None, old_short: str | None = None, now: str = "") -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    res = E.compute(ps)
    tx = E.texts(res)
    m, b, y = (parse(tx[k]) for k in ("W15_MAIN.csv", "W15_BOUND.csv", "W15_YEARS.csv"))
    rows = short_rows(m, b, ps)
    head = "Статус: %s · код sha256 %s" % (E.STATUS, E.sha_text("w15_bound.py", "w15_eval.py", "w15_doc.py"))
    sh = {r["variant"]: {k: str(v) for k, v in r.items()} for r in rows}
    rep = report(sh, m, b, y, head)
    bad = scan(rep)
    if bad:
        raise SystemExit("отчёт содержит запрещённые обороты %s — запись отказана" % bad)
    tx[SHORT_ID] = build_short(old_short, rows, now)
    tx["W15_REPORT.md"] = rep
    return tx


def _read(p):
    return p.read_text(encoding="utf-8") if p.exists() else None


def write(ps: C.Paths | None = None) -> None:
    ps = ps or C.Paths(wave=E.WAVE)
    tx = build_all(ps, _read(ps.rep / SHORT_ID), time.strftime("%d.%m.%Y %H:%M:%S"))       # всё посчитано и проверено до первой записи (№ 174)
    for n, s in tx.items():
        p = ps.rep / n
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(s, encoding="utf-8")
        tmp.replace(p)


def _history_bad(cur: str) -> list:
    """Дописывание (разд. 8а): версии каждого варианта идут 1, 2, … подряд, соседние версии различаются; стёртая или слитая прежняя версия — отказ."""
    by, bad = {}, []
    for r in parse_short(cur):
        by.setdefault(r["variant"], []).append(r)
    for v, rs in by.items():
        if [r["version"] for r in rs] != [str(i) for i in range(1, len(rs) + 1)]:
            bad.append("W15_SHORT.csv: версии строки %s не 1…n подряд (%s) — прежняя версия стёрта или изменена" % (v, [r["version"] for r in rs]))
        bad += ["W15_SHORT.csv: версии %s и %s строки %s совпадают — прежняя версия изменена" % (a["version"], b["version"], v) for a, b in zip(rs, rs[1:]) if all(a.get(c, "") == b.get(c, "") for c in COLS + STAT)]
    return bad


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    snap = lambda: {p.name: C.sha(p) for p in list(ps.rep.glob("W15_*")) + [ps.ckpt, ps.trials]}      # noqa: E731
    before, old = snap(), _read(ps.rep / SHORT_ID)
    tx, bad = build_all(ps, old, "—"), []
    for n, s in tx.items():
        cur = _read(ps.rep / n)
        if cur is None:
            bad.append("%s: нет файла" % n)
        elif n == SHORT_ID:
            fresh, last = latest(s), latest(cur)
            bad += _history_bad(cur)
            bad +=["%s: последняя версия строки %s ≠ пересчёту" % (n, k) for k in fresh if k not in last or any(last[k].get(c, "") != fresh[k][c] for c in COLS + STAT)]
        elif cur != s:
            bad.append("%s: файл ≠ пересчёту из рядов и таблиц" % n)
    return bad + ([] if snap() == before else ["выходы, CHECKPOINT или ALL_TRIALS изменились во время проверки"])


def main(a: list) -> int:
    if a == ["--write"]:
        write()
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: SHORT (последние версии), MAIN, BOUND, YEARS, REPORT = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

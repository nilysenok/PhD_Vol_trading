"""LEST HJ1: выходы расчёта в `docs/plany/lestnicy/HJ1/rezultat/`: STUPENI.csv, RESHENIE.csv, GODA_BUMAGI.csv, REZULTAT.md, MANIFEST.json (GATES_R.md пишет расчётчик по результатам команд).
Все числа текста берутся из строк таблицы (одни и те же значения, что в CSV); `check()` читает только CSV и пересчитывает решение и первую строку REZULTAT.md (проверки только читают).
"""
from __future__ import annotations

import csv
import json

from . import b2, spec as S

STATUS = "разработка (dev, t⁺ ≤ 31.12.2021); full 2017–2025 — только ворота цели; 2026 не открывалась; критерий В2 (Ж-346, Ж-347)"
HEAD = ["n", "name", "id", "params", "d", "w", "m", "J", "admitted", "m17_dev", "m17_full", "reserve_pct", "loss_dev_pct", "gate_value_m17_full", "gate_limit", "gate_pass",
        "tickers_ok_of17", "tickers_need", "tickers_pass", "years_ok_of5", "years_need", "years_pass", "crisis_pct", "crisis_limit", "crisis_pass", "b2_pass", "max_year_pct", "max_ticker_pct", "b3_pass"]
YN = lambda v: "да" if v else "нет"  # noqa: E731


def fnum(x) -> str:
    return "" if x is None else f"{x:.8f}"


def csv_row(r: dict, thr: dict, gate_v: float) -> list:
    return [r["n"], r["name"], r["id"], r["params"], YN(r["d"]), YN(r["w"]), YN(r["m"]), YN(r["J"]), YN(r["admitted"]), fnum(r["m17_dev"]), fnum(r["m17_full"]), f"{r['reserve_pct']:.4f}",
            f"{r['loss_dev_pct']:.4f}", fnum(r["m17_full"]), f"{gate_v:.4f}", YN(r["gate"]), r["tickers_ok"], thr["min_tickers"], YN(r["tickers"]), r["years_ok"], thr["min_years"], YN(r["years"]),
            "" if r["crisis_pct"] is None else f"{r['crisis_pct']:.4f}", thr["lim_pct"], YN(r["crisis"]), YN(r["b2"]), f"{r['max_year_pct']:.4f}", f"{r['max_ticker_pct']:.4f}", YN(r["b3"])]


def _write(path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("# " + STATUS + "\n")  # строка статуса — комментарий (читатели пропускают строки, начинающиеся с «# »)
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def decision_rows(rows: list, dec: dict) -> list:
    by = {r["name"]: r for r in rows}
    spec = [("В2", "выбор (действует)", "да", dec["B2"]), ("В1", "справочно: только ворота цели на full", "нет — на выбор не влияет", dec["B1"]),
            ("В3", f"справочно: год > {S.B3_YEAR} % или бумага > {S.B3_TICKER} % — провал; пороги назначены после просмотра чисел", "нет — на выбор не влияет", dec["B3"])]
    out = []
    for crit, what, infl, name in spec:
        r = by.get(name)
        out.append([crit, what, infl, name or "нет такой", r["id"] if r else "", fnum(r["m17_dev"]) if r else "", fnum(r["m17_full"]) if r else "", f"{r['reserve_pct']:.4f}" if r else "",
                    YN(r["admitted"]) if r else ""])
    return out


def first_line(rows: list, dec: dict) -> str:
    r = next(x for x in rows if x["name"] == dec["B2"]) if dec["B2"] else None
    if r is None:
        return "Выбранной ступени по В2 нет: ни одна допущенная ступень, включая опору K1E1, не прошла ворота и устойчивость"
    return f"Выбрана по В2: {r['name']} ({r['id']}), М17 full {r['m17_full']:.4f} (ворота ≤ {S.gate():.4f}), М17 dev {r['m17_dev']:.4f}, запас к цели {r['reserve_pct']:.1f} %"


def _fail_reasons(r: dict, thr: dict) -> str:
    why = []
    if not r["gate"]:
        why.append(f"ворота: М17 full {r['m17_full']:.4f} > {S.gate():.4f}")
    if not r["tickers"]:
        why.append(f"бумаг {r['tickers_ok']} из 17 < {thr['min_tickers']}")
    if not r["years"]:
        why.append(f"лет {r['years_ok']} из 5 < {thr['min_years']}")
    if not r["crisis"]:
        why.append("кризис 2020-02…04: " + ("окно пусто" if r["crisis_pct"] is None else f"{r['crisis_pct']:+.2f} % > {thr['lim_pct']}"))
    return "; ".join(why) or "проходит все четыре"


def report_md(rows: list, dec: dict, meta: dict, thr: dict) -> str:
    adm = [r for r in sorted(rows, key=lambda x: x["n"]) if r["admitted"]]
    t = [first_line(rows, dec), "", f"Статус: {STATUS}. Код sha {meta['code_sha'][:16]}; карточка sha {meta['card_sha'][:16]}; входы sha {meta['inputs_sha'][:16]}.", "",
         "## Что не сделано", *[f"- {x}" for x in meta["not_done"]], "", "## Отступления", *[f"- {x}" for x in meta["deviations"]], "",
         "## Допущенные ступени в порядке обхода (снизу вверх), В2", ""]
    t += [f"- {r['name']} ({r['id']}): {'ПРИНЯТА' if r['name'] == dec['B2'] else 'отвергнута'} — {_fail_reasons(r, thr)}" for r in adm]
    t += ["", "## Справочно (на выбор не влияет)", f"- В1 (только ворота): {dec['B1'] or 'нет'}; В3 (год > {S.B3_YEAR} % или бумага > {S.B3_TICKER} %): {dec['B3'] or 'нет'}.", "",
          "## Контроль воспроизведения", *[f"- {x}" for x in meta["controls"]], "", "## Реестр", f"- записей в `docs/otchety/gl3v/REESTR.csv` до: {meta['reg_before']['all']}, после: {meta['reg_after']['all']}; "
          f"наши регистрации {meta['reg_after']['reg']}, результаты {meta['reg_after']['res']}; N программы до {meta['reg_before']['n_program']}, после {meta['reg_after']['n_program']}.", "",
          "## Ступени (все числа — из STUPENI.csv)", "", "| № | ступень | допущена | М17 dev | М17 full | запас % | потеря dev % | бумаг ≤ 1,0 % | лет ≤ 1,0 % | кризис % | В2 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: x["n"]):
        cr = "—" if r["crisis_pct"] is None else f"{r['crisis_pct']:+.2f}"
        t.append(f"| S{r['n']:02d} | {r['name']} | {YN(r['admitted'])} | {r['m17_dev']:.4f} | {r['m17_full']:.4f} | {r['reserve_pct']:.1f} | {r['loss_dev_pct']:+.2f} | {r['tickers_ok']}/17 | {r['years_ok']}/5 | {cr} | {YN(r['b2'])} |")
    return "\n".join(t) + "\n"


def write_all(rows: list, devs: dict, dec: dict, meta: dict) -> list:
    """Запись выходов; существующие файлы не перезаписываются."""
    S.REZ.mkdir(parents=True, exist_ok=True)
    paths = {k: S.REZ / k for k in ("STUPENI.csv", "RESHENIE.csv", "GODA_BUMAGI.csv", "REZULTAT.md", "MANIFEST.json")}
    if any(p.exists() for p in paths.values()):
        raise SystemExit(f"выходы уже записаны: {[p.name for p in paths.values() if p.exists()]} (не перезаписываются)")
    thr, gate_v = S.thresholds(), S.gate()
    _write(paths["STUPENI.csv"], HEAD, [csv_row(r, thr, gate_v) for r in sorted(rows, key=lambda x: x["n"])])
    _write(paths["RESHENIE.csv"], ["criterion", "what", "influences_choice", "step", "id", "m17_dev", "m17_full", "reserve_pct", "admitted"], decision_rows(rows, dec))
    gb = [[r["name"], "year", y, f"{v:.4f}"] for r in sorted(rows, key=lambda x: x["n"]) for y, v in devs[r["name"]]["year_pct"].items()]
    gb += [[r["name"], "ticker", t, f"{v:.4f}"] for r in sorted(rows, key=lambda x: x["n"]) for t, v in sorted(devs[r["name"]]["tick_pct"].items())]
    _write(paths["GODA_BUMAGI.csv"], ["step", "kind", "key", "loss_vs_k1e1_pct"], gb)
    paths["REZULTAT.md"].write_text(report_md(rows, dec, meta, thr), encoding="utf-8")
    paths["MANIFEST.json"].write_text(json.dumps({k: meta[k] for k in ("card_sha", "code_sha", "inputs_sha", "reg_before", "reg_after", "controls")} | {"thresholds": thr, "gate": gate_v, "decision": dec,
                                                  "series_files": sorted(p.name for p in S.OUT.glob("*.parquet"))}, indent=1, ensure_ascii=False), encoding="utf-8")
    return [str(p) for p in paths.values()]


def _read_csv(path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("# ")))


def check() -> list:
    """Только чтение: решение пересчитывается из STUPENI.csv и совпадает с RESHENIE.csv; первая строка REZULTAT.md — выбранная ступень; В1, В3 помечены справочными."""
    bad, st = [], _read_csv(S.REZ / "STUPENI.csv")
    thr, gate_v = S.thresholds(), S.gate()
    rows = []
    for r in st:
        rows.append({"name": r["name"], "n": int(r["n"]), "admitted": r["admitted"] == "да", "gate": r["gate_pass"] == "да", "b2": r["b2_pass"] == "да", "b3": r["b3_pass"] == "да",
                     "m17_full": float(r["m17_full"]), "id": r["id"], "m17_dev": float(r["m17_dev"]), "reserve_pct": float(r["reserve_pct"])})
        if (float(r["m17_full"]) <= gate_v) != rows[-1]["gate"]:
            bad.append(f"{r['name']}: ворота не пересчитываются из М17 full")
        if (r["tickers_pass"] == "да") != (int(r["tickers_ok_of17"]) >= thr["min_tickers"]) or (r["years_pass"] == "да") != (int(r["years_ok_of5"]) >= thr["min_years"]):
            bad.append(f"{r['name']}: пороги бумаг / лет не пересчитываются из счётчиков")
        if (r["crisis_pct"] != "" and float(r["crisis_pct"]) <= thr["lim_pct"]) != (r["crisis_pass"] == "да"):
            bad.append(f"{r['name']}: порог кризиса не пересчитывается из потери в окне")
        want_b2 = rows[-1]["gate"] and r["tickers_pass"] == "да" and r["years_pass"] == "да" and r["crisis_pass"] == "да"
        if want_b2 != rows[-1]["b2"]:
            bad.append(f"{r['name']}: итог В2 не равен «все четыре»")
    dec = b2.decide(rows)
    rs = {r["criterion"]: r for r in _read_csv(S.REZ / "RESHENIE.csv")}
    for k in ("В1", "В2", "В3"):
        if rs[k]["step"] != (dec[{"В1": "B1", "В2": "B2", "В3": "B3"}[k]] or "нет такой"):
            bad.append(f"{k}: РЕШЕНИЕ.csv ≠ пересчёт ({rs[k]['step']} против {dec})")
    if not rs["В1"]["influences_choice"].startswith("нет") or not rs["В3"]["influences_choice"].startswith("нет") or rs["В2"]["influences_choice"] != "да":
        bad.append("пометки влияния на выбор В1, В2, В3 неверны")
    head = (S.REZ / "REZULTAT.md").read_text(encoding="utf-8").splitlines()[0]
    if head != first_line(rows, dec):
        bad.append(f"первая строка REZULTAT.md ≠ пересчёт: {head!r}")
    return bad

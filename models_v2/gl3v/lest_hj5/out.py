"""LEST HJ5: выходы в `docs/plany/lestnicy/HJ5/rezultat/`: STUPENI.csv, RESHENIE.csv, GODA_BUMAGI.csv, REZULTAT.md, MANIFEST.json. Все числа берутся из таблицы строк (она — из рядов).
В шапке каждого csv — статус, версия кода, хэш входов (`proverka.md` п. 4); читатель — `pandas.read_csv(comment="#")`."""
from __future__ import annotations

import io
import json

import pandas as pd

from . import crit, spec as S

STATUS = "разработка; dev (t⁺ ≤ 31.12.2021) — выбор, full (2017–2025) — только ворота; выборка 2026 не открывалась; на выбор влияет только В2"
YN = {True: "да", False: "нет", None: "не считался"}


def header(sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n"


def f6(x) -> str | float:
    return "" if x is None or x != x else round(float(x), 6)


def stupeni_frame(rows: list) -> pd.DataFrame:
    out = []
    for r in rows:
        ln = crit.b2_lines(r)
        p2, p1 = crit.all_pass(r), crit.passes(r, "b1")
        out.append({"№": r["n"], "ступень": r["name"], "id": r["id"], "КЛ": r["kl"], "параметров": r["params"], "оценок_dev": r["estimates"], "k": r["k"],
                    "d": YN[r["d"]], "w": YN[r["w"]], "m": YN[r["m"]], "J": YN[r["J"]], "допущена_к_выбору": YN[r["admitted"]],
                    "М17_dev": f6(r["m17_dev"]), "М17_full": f6(r["m17_full"]), "запас_к_цели_%": f6(crit.reserve_pct(r["m17_full"])),
                    "потеря_dev_%": f6(r["loss_pct"]), "бумаг_≤1%": crit.count_le(r["tickers"], S.LIM_PCT), "порог_бумаг": S.MIN_TICKERS,
                    "прошла_бумаги": YN[ln["tickers"]], "лет_≤1%": crit.count_le(r["years"], S.LIM_PCT), "порог_лет": S.MIN_YEARS, "прошла_годы": YN[ln["years"]],
                    "кризис_2020_%": f6(r["crisis_pct"]), "прошла_кризис": YN[ln["crisis"]], "порог_ворот_full": S.GATE, "прошла_ворота_full": YN[ln["gate"]],
                    "прошла_В2": YN[p2] if r["admitted"] else "нет (не допущена)", "В1_ворота": YN[p1],
                    "В3_бумаг_≤3%_против_E1": crit.count_le(r["tickers_e1"], S.B3_LIM_PCT), "В3_лет_≤3%_против_E1": crit.count_le(r["years_e1"], S.B3_LIM_PCT),
                    "В3_5из5": YN[crit.passes(r, "b3a")], "В3_4из5": YN[crit.passes(r, "b3b")], "full_считался": YN[r["full_computed"]]})
    return pd.DataFrame(out)


def pick_row(rows: list, name: str | None) -> dict | None:
    return next((r for r in rows if r["name"] == name), None)


def reshenie_frame(rows: list, picks: dict) -> pd.DataFrame:
    out = []
    for k in crit.KEYS:
        r = pick_row(rows, picks[k])
        note = "решает выбор по карточке (раздел «Критерий выбора»)" if k == "b2" else "справочно, на выбор не влияет (Ж-347)"
        out.append({"критерий": crit.LABEL[k], "статус": "решает" if k == "b2" else "справочно", "ступень": r["name"] if r else "нет", "id": r["id"] if r else "",
                    "№": r["n"] if r else "", "параметров": r["params"] if r else "", "М17_dev": f6(r["m17_dev"]) if r else "", "М17_full": f6(r["m17_full"]) if r else "",
                    "запас_к_цели_%": f6(crit.reserve_pct(r["m17_full"])) if r else "", "примечание": note})
    return pd.DataFrame(out)


def goda_frame(rows: list) -> pd.DataFrame:
    out = []
    for r in rows:
        for key, tag in (("years", "год"), ("tickers", "бумага")):
            for k in sorted(r[key]):
                out.append({"id": r["id"], "разрез": tag, "ключ": k, "потеря_против_базы_%": f6(r[key][k]), "потеря_против_E1_%": f6(r[key + "_e1"][k])})
    return pd.DataFrame(out)


def write_csv(df: pd.DataFrame, path, sha: dict) -> None:
    path.write_text(header(sha) + df.to_csv(index=False))


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def read_csv_text(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица так, как её прочитает читатель файла (круговой проход через csv)."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def rezultat_text(rows: list, picks: dict, sha: dict, ctrl: dict, n_reg: dict, notes: list) -> str:
    w = pick_row(rows, picks["b2"])
    first = (f"Выбрана по В2: {w['id']} ({w['name']}), М17 full {w['m17_full']:.4f} (цель {S.TARGET}, ворота {S.GATE}), М17 dev {w['m17_dev']:.4f}" if w else "Выбрана по В2: НЕТ — ни одна допущенная ступень не прошла")
    L = [first, "", f"Статус: {STATUS}.", ""]
    L += ["## Решение", ""] + [f"- {crit.LABEL[k]}: {picks[k] or 'нет'}" for k in crit.KEYS]
    L += ["", "В1 и В3 — справочные колонки (Ж-347), на выбор не влияют.", "", "## Ступени ниже выбранной (допущенные и нет)", ""]
    for r in rows:
        if w and r["n"] >= w["n"]:
            break
        ln = crit.b2_lines(r)
        why = [k for k, v in (("бумаги", ln["tickers"]), ("годы", ln["years"]), ("кризис", ln["crisis"]), ("ворота full", ln["gate"])) if v is False]
        L.append(f"- № {r['n']} {r['name']}: {'допущена' if r['admitted'] else 'не допущена условием HAR-J'}; потеря dev {r['loss_pct']:+.2f} %, "
                 f"бумаг {crit.count_le(r['tickers'], S.LIM_PCT)}/17, лет {crit.count_le(r['years'], S.LIM_PCT)}/5, кризис {r['crisis_pct']:+.2f} %"
                 f"{', М17 full ' + format(r['m17_full'], '.4f') if r['m17_full'] is not None else ''}; не прошла: {', '.join(why) or '—'}")
    L += ["", "## Контроли воспроизведения", ""] + [f"- {k}: {v}" for k, v in ctrl.items()]
    L += ["", "## Что не сделано", "", "- ступени выше выбранной по В2 на full не считались, если В1 и В3 уже решены (ленивый full, `crit.walk`); в таблице — «не считался»", "- независимая проверка (раздел П) — отдельный лист"]
    L += ["", "## Отступления", ""] + [f"- {x}" for x in notes]
    L += ["", "## sha и реестр", "", f"- код {sha['code']}", f"- карточка {sha['card']}", f"- входы {sha['inputs']}",
          f"- реестр: пар (id, h) до регистрации {n_reg['before']}, после {n_reg['after']}; N программы {n_reg['n_before']} → {n_reg['n_after']}", ""]
    return "\n".join(L)


def manifest(sha: dict, ctrl: dict, n_reg: dict, picks: dict) -> str:
    return json.dumps({"status": STATUS, "sha": sha, "controls": ctrl, "registry": n_reg, "picks": picks, "gate": S.GATE, "target": S.TARGET}, indent=1, sort_keys=True, ensure_ascii=False)

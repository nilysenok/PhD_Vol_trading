"""Т-005, Л28: команда `cel.py --svod` — сводка трёх чисел Т-005 по открытиям ворот. Читает ТОЛЬКО `cel/reestr.csv`, `cel/vorota.csv`, `cel/vorota_dop.csv` и сохранённые ряды открытых пар
`cel/vorota/<№>/` (бары ворот не читает, `D.gate()` не вызывает); печатает и пишет `docs/plany/trend/CEL_SVOD.md`.
Содержимое: таблица открытий (по паре два блока S3, S4; строки не шире 60 знаков; имена — списком под таблицей); три числа: (1) попытки (строки реестра + 80 Т-003) и открытия нарастающим итогом;
(2) DSR лучшей по `mera_pair_t` пары (S3 и S4) при N = открытия и N = попытки + открытия — формула `chest_k2.dsr`, ряд портфеля `cel_itog_lib.port_series`, разброс — по Шарпам открытых точек на
воротах (как в CEL_ITOG.md); (3) доля совпадения знака избыточного Шарпа разработки и ворот — по разным открытым точкам (S3, S4, вместе) и по парам (обе совпали)."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

SVOD = D.ROOT / "docs" / "plany" / "trend" / "CEL_SVOD.md"
T003 = 80                       # варианты Т-003 на тех же годах (дневные бары)
WIDTH = 60
STRATS = ("S3", "S4")


def pc(x):
    return f"{100 * float(x):.1f}"


def sign(x):
    return int(x > 0) - int(x < 0)


def dop_by_num(dop_rows):
    return {r["num"]: r for r in dop_rows}


def pair_values(row, dop):
    """Исправленные числа открытия: wr_t, lag_wr_t, мера_t каждой стратегии, мера пары и планка (из `vorota_dop.csv`; нет строки — прежние числа `vorota.csv`, wr_t = wr)."""
    out = {}
    for s in STRATS:
        out[s] = {"sharpe": float(row[f"{s}_sharpe"]), "ret": float(row[f"{s}_ret"]), "expo": float(row[f"{s}_expo"]), "tpy": float(row[f"{s}_tpy"]), "dd": float(row[f"{s}_dd"]),
                  "wr_t": float(dop[f"{s}_wr_t"]) if dop and dop.get(f"{s}_wr_t") else float(row[f"{s}_wr"]),
                  "lag": [float(row[f"{s}_lag_{k}"]) for k in ("sharpe", "ret", "dd")] + [float(dop[f"{s}_lag_wr_t"]) if dop and dop.get(f"{s}_lag_wr_t") else float(row[f"{s}_lag_wr"])]}
    mp = float(dop["mera_pair_t"]) if dop and dop.get("mera_pair_t") else float(row["mera_pair"])
    pl = int(float(dop["planka_t"])) if dop and dop.get("planka_t") else int(float(row["planka"]))
    return out, mp, pl


def open_block(row, dop):
    """Строки блока открытия (≤ 60 знаков): заголовок и по три строки на стратегию."""
    vals, mp, pl = pair_values(row, dop)
    lines = [f"№{row['num']}  мера пары {pc(mp)} %  планка {pl}"]
    for s in STRATS:
        v = vals[s]
        lines += [f"{s} Шарп {v['sharpe']:.3f} дох {v['ret']:.2f}%/г эксп {v['expo']:.1f}%",
                  f"   сделок/г {v['tpy']:.1f} просадка {v['dd']:.1f}% дней+ {v['wr_t']:.1f}%",
                  f"   отстав.%: Ш {pc(v['lag'][0])} д {pc(v['lag'][1])} п {pc(v['lag'][2])} дн {pc(v['lag'][3])}"]
    return lines


def wrapped_name(name):
    """Split long identifiers at '+'; concatenated payloads remain exact."""
    out, current = [], ""
    for i, token in enumerate(name.split("+")):
        piece = ("+" if i else "") + token
        if current and len(current + piece) > WIDTH - 1:
            out.append(" " + current)
            current = ""
        while len(piece) > WIDTH - 1:
            out.append(" " + piece[:WIDTH - 1])
            piece = piece[WIDTH - 1:]
        current += piece
    if current:
        out.append(" " + current)
    return out


def names_lines(rows):
    out = []
    for r in rows:
        for s in STRATS:
            line = f"{r['num']} {s} {r[s.lower()]}"
            ind = "  " if len(r[s.lower()]) + 2 <= WIDTH else " "                                     # Л68: двойник `exd` точки круга 35 из 58 знаков — 59 знаков; отступ в один знак, иначе строка шире блока
            if len(line) <= WIDTH:
                out.append(line)
            elif len(ind + r[s.lower()]) <= WIDTH:
                out += [f"{r['num']} {s}", ind + r[s.lower()]]
            else:
                out += [f"{r['num']} {s}", *wrapped_name(r[s.lower()])]
    return out


def attempts_table(reestr, n_open):
    """Попытки и открытия нарастающим итогом: по кругам (строки реестра, + 80 Т-003; открытия к моменту названия вариантов круга — `cel_vorota.OPENED_BEFORE`), и итог сейчас."""
    k = reestr["krug"].fillna(1).astype(int)
    lines, cum = [" круг  строк  всего  попыток  открытий*"], 0
    for c in sorted(k.unique()):
        cum += int((k == c).sum())
        op = min({1: 0, **V.OPENED_BEFORE}.get(int(c), n_open), n_open)
        lines.append(f"{int(c):>5} {int((k == c).sum()):>6} {cum:>6} {cum + T003:>8} {op:>9}")
    lines += [f"итого: попыток {cum + T003} (реестр {cum} + {T003}), открытий {n_open};", f"попытки + открытия = {cum + T003 + n_open}", "* открытий к моменту названия вариантов круга"]
    return lines, cum + T003


def best_num(rows, dops):
    """Номер открытия с наименьшей мерой пары (исправленной); равенство — раньше."""
    return min((round(pair_values(r, dops.get(r["num"]))[1], 9), int(r["num"])) for r in rows)[1]


def dsr_rows(rows, dops, loader, kr, attempts):
    """DSR лучшей пары по обеим стратегиям при N = открытия и N = попытки + открытия; ряд портфеля — сохранённый ряд открытия. Разброс — по Шарпам открытых точек (все открытия)."""
    num = best_num(rows, dops)
    row = next(r for r in rows if int(r["num"]) == num)
    saved, out = loader(row), []
    for s in STRATS:
        wc = saved[s][0]
        ps = L.port_series(wc, M.rows_of(wc, *L.WIN), kr)
        trials = [float(r[f"{s}_sharpe"]) for r in rows]
        for n in (len(rows), attempts + len(rows)):
            try:
                d = L.dsr(ps, trials, n_trials=n)
                out.append((s, n, d))
            except ValueError:
                out.append((s, n, None))
    return num, out


def dsr_wrap(line):
    """Keep fitting rows exact; wrap overflow without changing numeric tokens."""
    if len(line) <= WIDTH:
        return [line]
    lines = textwrap.wrap(line, width=WIDTH, subsequent_indent="    ",
                          break_long_words=False, break_on_hyphens=False)
    if any(len(part) > WIDTH for part in lines):
        raise ValueError("DSR display token exceeds table width")
    return lines


def dsr_block(s, n, d):
    """Lossless display of one DSR result, including undefined results."""
    line = (f"{s:>4} {n:>6} {d['sharpe']:.3f} {d['T']:>5} {d['skew']:.2f} {d['kurt']:>6.2f} {d['var']:.4f} {d['sr0']:.3f} {d['dsr']:.4f}"
            if d else f"{s:>4} {n:>6}  DSR не определён (знаменатель ≤ 0)")
    return dsr_wrap(line)


def has_dev(dev, name):
    """Есть ли у точки Шарп разработки. Двойник `exd` круга 11 открывается только в воротах и в реестр не входит (`cel_grid11.twin_name`), разработка его не считала — знака разработки нет, в совпадение он не входит. Любая иная точка без строки реестра — ошибка данных (KeyError), не пропуск."""
    if name in dev:
        return True
    if name.endswith("+exd"):
        return False
    raise KeyError(name)


def sign_rows(reestr, rows):
    """Знак избыточного Шарпа разработки (реестр) и ворот (первое открытие точки): по разным точкам S3, S4, вместе и по парам. Возвращает (строки, число совпавших и всех, несовпавшие)."""
    dev = dict(zip(reestr["name"], reestr["sharpe"]))
    seen, per = {}, {s: [] for s in STRATS}
    for r in rows:
        for s in STRATS:
            n = r[s.lower()]
            if n not in seen:
                seen[n] = float(r[f"{s}_sharpe"])
                if has_dev(dev, n):
                    per[s].append((n, sign(dev[n]) == sign(seen[n])))
    both = [sign(dev[r["s3"]]) == sign(float(r["S3_sharpe"])) and sign(dev[r["s4"]]) == sign(float(r["S4_sharpe"]))
            for r in rows if has_dev(dev, r["s3"]) and has_dev(dev, r["s4"])]
    cnt = {s: (sum(ok for _, ok in per[s]), len(per[s])) for s in STRATS}
    cnt["вместе"] = (cnt["S3"][0] + cnt["S4"][0], cnt["S3"][1] + cnt["S4"][1])
    cnt["пары (обе)"] = (sum(both), len(both))
    bad = [n for s in STRATS for n, ok in per[s] if not ok]
    return cnt, bad


def build_svod(reestr, rows, dop_rows, loader, kr):
    """(текст CEL_SVOD.md, числа, строки таблиц); чистая функция от файлов: реестр, открытия, исправленные числа, загрузчик сохранённых рядов `loader(row) → {S3: (wc, wn), S4: …}`, ряд ставки kr."""
    dops = dop_by_num(dop_rows)
    table = [x for r in rows for x in open_block(r, dops.get(r["num"])) + [""]]
    att_lines, attempts = attempts_table(reestr, len(rows))
    num, dsr = dsr_rows(rows, dops, loader, kr, attempts)
    cnt, bad = sign_rows(reestr, rows)
    head = [" стр      N  Шарп     T  g3     g4    дисп.  SR0   DSR"]
    dl = head + [line for s, n, d in dsr for line in dsr_block(s, n, d)]
    sg = [f"{k}: совпал знак у {a} из {b} ({100 * a / b:.1f} %)" for k, (a, b) in cnt.items()]
    out = ["# CEL_SVOD — сводка трёх чисел Т-005 по открытиям ворот (генерируется `scripts/trend/cel.py --svod`, не править руками)", "",
           f"Источники: `cel/reestr.csv` ({len(reestr)} строк), `cel/vorota.csv` и `cel/vorota_dop.csv` ({len(rows)} открытий), сохранённые ряды `cel/vorota/<№>/`; бары ворот не читаются. "
           "Числа ворот — исправленные (`wr_t`, мера пары и планка из `vorota_dop.csv`). Лучший вариант выбран по воротам: число при нём — потолок, не оценка вне выборки.", "",
           "## Открытия ворот (по паре два блока: S3, S4)", "", "```", *table, "```", "", "Имена открытых точек:", "", "```", *names_lines(rows), "```", "",
           "## Число 1. Попытки и открытия нарастающим итогом", "", "```", *att_lines, "```", "",
           "Попытки — строки реестра разработки (все точки, включая 4 повтора `+r7`) плюс 80 вариантов Т-003; открытия — строки `cel/vorota.csv`.", "",
           f"## Число 2. DSR лучшей по мере пары (открытие {num})", "", "```", *dl, "```", "",
           "Формула — как в CEL_ITOG.md (Bailey, López de Prado 2014; `chest_k2.dsr`): шкала одного дня; g3, g4 — асимметрия и эксцесс (не избыточный) дневного избыточного ряда портфеля лучшей пары; "
           "T — число дней; дисперсия Шарпов проб (ddof = 1) — по Шарпам стратегии в ВСЕХ открытиях ворот (повтор точки в нескольких открытиях считается каждый раз); N — число проб в поправке "
           "(открытия; попытки + открытия).", "",
           "## Число 3. Доля совпадения знака избыточного Шарпа разработки и ворот", "", "```", *sg, "```", "",
           "Точки считаются по разным именам (первое открытие точки); знак нуля — ноль; «пары» — открытия, где совпал знак у обеих стратегий; считаются строки открытий, у которых обе точки есть в реестре. Знак разработки — столбец `sharpe` реестра.",
           "Не совпал знак у: " + (", ".join(bad) if bad else "— (совпали все)") + ".", ""]
    return "\n".join(out), {"best": num, "dsr": dsr, "sign": cnt, "attempts": attempts, "open": len(rows)}, table


def fenced_lines(text):
    """Строки внутри блоков ``` (таблицы сводки): все обязаны быть не шире WIDTH знаков."""
    out, inside = [], False
    for ln in text.splitlines():
        if ln.startswith("```"):
            inside = not inside
        elif inside:
            out.append(ln)
    return out


def read_reestr_all():
    """Строки реестра ВСЕХ кругов (Л35: номер последнего круга берётся из файла, не константой); попытки = эти строки + 80 (Т-003)."""
    return R.read_reestr(last_krug=int(pd.read_csv(R.REESTR, usecols=["krug"])["krug"].max()))


def cmd_svod(path=SVOD):
    import chest_lib as CL
    reestr = read_reestr_all()
    rows, dop = V.read_rows(V.VOROTA), V.read_dop(R.CEL / V.DOP_NAME)[1]
    text, nums, table = build_svod(reestr, rows, dop, lambda row: L.load_pair(row["num"], row, R.CEL / "vorota"), CL.kr_diss())
    too_long = [x for x in fenced_lines(text) if len(x) > WIDTH]
    if too_long:
        raise SystemExit(f"--svod: строки таблицы шире {WIDTH} знаков: {too_long[:2]}")
    Path(path).write_text(text, encoding="utf-8")
    print(text)
    print(f"CEL_SVOD.md записан; лучшая пара — открытие {nums['best']}")
    return nums


if __name__ == "__main__":
    assert sign(-0.5) == -1 and sign(0.0) == 0 and np.isclose(float(pc(0.8)), 80.0)
    print("OK")

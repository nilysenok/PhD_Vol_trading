"""Т-006, Л29: `cel.py --svod` на календарной шкале — открытия ворот в двух периодах рядом и строка января–февраля 2026; три числа Т-005 (смысл прежний). Читает ТОЛЬКО `cel/reestr.csv`, `cel/vorota.csv`,
`cel/vorota_dop.csv`, `cel/vorota_k.csv` и сохранённые ряды открытых пар `cel/vorota/<№>/` (бары ворот не читает, `D.gate()` не вызывает); пишет `docs/plany/trend/CEL_SVOD.md`.
Мера пары и планка — `mera_pair_k` / `planka_k` основного периода (03.01.2022 … 03.02.2026), рядом прежняя `mera_pair_t` и `planka_t`; лучший вариант — по `mera_pair_k` (равенство — раньше).
Короткий режим `--svod --krug N --nomera a-b`: только открытия круга N и три числа (файл не пишется) — для отчёта владельцу."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_svod3 as S3  # noqa: E402
import cel_vorota as V  # noqa: E402

WIDTH = SV.WIDTH
PCT = {"lag_sharpe", "lag_ret_k", "lag_dd", "lag_wr_t", "mera_k"}
# (подпись, ключ, формат): строки блока открытия; отставания и мера — в процентах
ROWS = [("Шарп", "sharpe", ".3f"), ("Шарп кал.", "sharpe_kal", ".3f"), ("дох %/г", "ret_k", ".2f"), ("эксп %", "expo", ".1f"), ("сдл/г", "tpy_k", ".1f"), ("просад %", "dd", ".1f"),
        ("дней+ %", "wr_t", ".1f"), ("от Ш %", "lag_sharpe", ".1f"), ("от дох %", "lag_ret_k", ".1f"), ("от прос %", "lag_dd", ".1f"), ("от дн %", "lag_wr_t", ".1f"), ("мера %", "mera_k", ".1f")]


def by_num(krows):
    """{№: {период: строка vorota_k.csv}}; у открытия нужны все три периода."""
    out = {}
    for r in krows:
        out.setdefault(r["num"], {})[r["period"]] = r
    bad = [n for n, d in out.items() if set(d) != {p[0] for p in K.PERIODS}]
    if bad:
        raise SystemExit(f"vorota_k.csv: у открытий {bad} нет всех трёх периодов (`cel.py --kal-vorota`)")
    return out


def cell(r, s, key, f):
    x = r[f"{s}_{key}"]
    return "-" if x == "" else format(float(x) * (100 if key in PCT else 1), f)


def bd_lines(bd):
    """Л31а: у пары с дивидендами под блоком — «без дивидендов»: Шарп и доходность в год основного периода (03.01.2022 … 03.02.2026) основ обеих стратегий (`vorota_bd.csv`); две строки ≤ 60 знаков."""
    r = bd[K.MAIN]
    cells = [f"{s} {cell(r, s, 'sharpe', '.3f')}/{cell(r, s, 'ret_k', '.2f')}" for s in K.STRATS]
    return ["без дивидендов: Шарп / доходность %/г", "  " + "  ".join(cells)]


def open_block(num, ks, old_mp, old_pl, bd=None):
    """Строки блока открытия (≤ 60 знаков): мера пары и планка основного периода (рядом прежние), блоки S3 и S4 в двух периодах рядом, строка января–февраля 2026 (за период, не в год);
    у пары с дивидендами (bd — {период: строка `vorota_bd.csv`}) — ещё строки «без дивидендов»."""
    a, b, j = ks["2022_2026"], ks["2022_2025"], ks["2026"]
    lines = [f"№{num}  мера пары {SV.pc(a['mera_pair_k'])} % (было {SV.pc(old_mp)})  планка {int(float(a['planka_k']))} (было {old_pl})",
             f"{'':<10}{'S3 22-26':>9}{'S3 22-25':>9}  {'S4 22-26':>9}{'S4 22-25':>9}"]
    for label, key, f in ROWS:
        c = [cell(a, "S3", key, f), cell(b, "S3", key, f), cell(a, "S4", key, f), cell(b, "S4", key, f)]
        lines.append(f"{label:<10}{c[0]:>9}{c[1]:>9}  {c[2]:>9}{c[3]:>9}")
    lines.append(f"2026: {j['n_ses']} сессий, за период (не в год), без Шарпа:")
    for s in K.STRATS:
        lines += [f"{s} дох {cell(j, s, 'ret_per', '.2f')}% сд {cell(j, s, 'ntr', '.1f')} эксп {cell(j, s, 'expo', '.1f')}%", f"   просад {cell(j, s, 'dd', '.1f')}% дней+ {cell(j, s, 'wr_t', '.1f')}%"]
    return lines + (bd_lines(bd) if bd else [])


def best_num_k(kmap):
    """Номер открытия с наименьшей `mera_pair_k` основного периода; при равной мере — меньшая сумма мер двух стратегий (то же правило, что у `--itog3`: `cel_svod3.pair_key`), затем раньше."""
    return min(S3.pair_key(n, d[K.MAIN]) for n, d in kmap.items())[2]


def dsr_best(num, rows, loader, kr, attempts):
    """DSR лучшей пары по обеим стратегиям при N = открытия и N = попытки + открытия (как `cel_svod.dsr_rows`, но пара задана номером)."""
    row = next(r for r in rows if int(r["num"]) == num)
    saved, out = loader(row), []
    for s in SV.STRATS:
        wc = saved[s][0]
        ps = L.port_series(wc, M.rows_of(wc, *L.WIN), kr)
        trials = [float(r[f"{s}_sharpe"]) for r in rows]
        for n in (len(rows), attempts + len(rows)):
            try:
                out.append((s, n, L.dsr(ps, trials, n_trials=n)))
            except ValueError:
                out.append((s, n, None))
    return out


def dsr_lines(dsr):
    head = [" стр      N  Шарп     T  g3     g4    дисп.  SR0   DSR"]
    return head + [f"{s:>4} {n:>6} {d['sharpe']:.3f} {d['T']:>5} {d['skew']:.2f} {d['kurt']:>6.2f} {d['var']:.4f} {d['sr0']:.3f} {d['dsr']:.4f}" if d else f"{s:>4} {n:>6}  DSR не определён (знаменатель ≤ 0)"
                   for s, n, d in dsr]


def target_line(kmap):
    """Цели напечатаны на шкале «сессии / 252»; на календарной — цель × (сессий 2022–2025 / 252) / 4 (посчитано из числа сессий)."""
    ses = int(next(iter(kmap.values()))["2022_2025"]["n_ses"])
    f = ses / 252 / 4.0
    t3, t4 = M.TARGETS["S3"]["ret"], M.TARGETS["S4"]["ret"]
    return (f"Цели доходности ({t3:g} / {t4:g} % в год) напечатаны на шкале «сессии / 252» (2022–2025: {ses} сессий = {ses / 252:.3f} года при 4 календарных); "
            f"на календарной шкале были бы {t3 * f:.2f} / {t4 * f:.2f} % (справочно; цели не пересчитаны, мера считается по напечатанным).")


def build_svod_k(reestr, rows, dop_rows, krows, loader, kr, only=None, bdrows=()):
    """(текст, числа, строки таблицы) — чистая функция от файлов. only — множество номеров открытий для таблицы (короткий режим), None — все."""
    dops, kmap = SV.dop_by_num(dop_rows), by_num(krows)
    bdmap = {}
    for x in bdrows:
        bdmap.setdefault(x["num"], {})[x["period"]] = x
    shown = [r for r in rows if only is None or int(r["num"]) in only]
    table, changed = [], []
    for r in rows:
        _, old_mp, old_pl = SV.pair_values(r, dops.get(r["num"]))
        new_pl = int(float(kmap[r["num"]][K.MAIN]["planka_k"]))
        if new_pl != old_pl:
            changed.append(f"№{r['num']}: {old_pl} → {new_pl}")
        if r in shown:
            table += ([""] if table else []) + open_block(r["num"], kmap[r["num"]], old_mp, old_pl, bdmap.get(r["num"]))
    att_lines, attempts = SV.attempts_table(reestr, len(rows))
    num = best_num_k(kmap)
    dsr = dsr_best(num, rows, loader, kr, attempts)
    cnt, bad = SV.sign_rows(reestr, rows)
    sg = [f"{k}: совпал знак у {a} из {b} ({100 * a / b:.1f} %)" for k, (a, b) in cnt.items()]
    t007, num_dv = t007_block(rows, kmap, loader, kr, attempts)
    nums = {"best": num, "best_dv": num_dv, "dsr": dsr, "sign": cnt, "attempts": attempts, "open": len(rows), "changed": changed}
    plan = f"Планка по `planka_k` (календарная шкала, основной период) против прежней `planka_t`: меняется у {len(changed)} из {len(rows)} открытий" + (": " + "; ".join(changed) + "." if changed else ".")
    if only is not None:                                                      # короткий режим: открытия круга и три числа
        short = [f"# Открытия {sorted(only)[0]}–{sorted(only)[-1]} (короткий режим `--svod --krug --nomera`; обозначения — CEL_SVOD.md) и три числа Т-005", "", "```", *table, "```", "", target_line(kmap), "", plan, "",
                 "Число 1: " + att_lines[-3] + " " + att_lines[-2], "", f"Число 2: DSR лучшей по `mera_pair_k` пары (открытие {num})", "```", *dsr_lines(dsr), "```", "", "Число 3:", "```", *sg, "```", "", *t007]
        return "\n".join(short), nums, table
    scope = "все открытия"
    out = ["# CEL_SVOD — сводка открытий ворот на календарной шкале и три числа Т-005 (генерируется `scripts/trend/cel.py --svod`, не править руками)", "",
           f"Источники: `cel/reestr.csv` ({len(reestr)} строк), `cel/vorota.csv`, `cel/vorota_dop.csv`, `cel/vorota_k.csv` ({len(rows)} открытий), сохранённые ряды `cel/vorota/<№>/`; бары ворот не читаются. "
           "Лучший вариант выбран по воротам: число при нём — потолок, не оценка вне выборки.", "",
           "## Открытия ворот: два периода рядом (по паре блоки S3 и S4)", "",
           "22-26 — основной период, 03.01.2022 … 03.02.2026 (мера, планка и выбор — по нему); 22-25 — 03.01.2022 … 30.12.2025 («как в печати»). Доходность и сделки «в год» — на календарной шкале "
           "(4 + 34/365 и 4 года), «Шарп кал.» — справочно (Шарп × √(сессий / лет / 252)); просадка — по правилу (среднее по бумагам). Строка 2026 — 01.01 … 03.02.2026, по ней ничего не выбирается. "
           f"Показаны: {scope}." + (" Под блоком пары с дивидендами — «без дивидендов»: Шарп и доходность в год той же точки без дивидендов (`cel/vorota_bd.csv`)." if bdmap else ""), "", "```", *table, "```", "", target_line(kmap), "", plan, "",
           "Имена открытых точек:", "", "```", *SV.names_lines(shown), "```", "",
           "## Число 1. Попытки и открытия нарастающим итогом", "", "```", *att_lines, "```", "",
           "Попытки — строки реестра разработки (все точки, включая 4 повтора `+r7`) плюс 80 вариантов Т-003; открытия — строки `cel/vorota.csv`.", "",
           f"## Число 2. DSR лучшей по `mera_pair_k` пары (открытие {num})", "", "```", *dsr_lines(dsr), "```", "",
           "Формула — как в CEL_ITOG.md (`chest_k2.dsr`): шкала одного дня; ряд портфеля лучшей пары за основной период; дисперсия Шарпов проб (ddof = 1) — по Шарпам стратегии во ВСЕХ открытиях "
           "(прежняя формула Шарпа); N — число проб в поправке (открытия; попытки + открытия).", "",
           "## Число 3. Доля совпадения знака избыточного Шарпа разработки и ворот", "", "```", *sg, "```", "",
           "Точки считаются по разным именам (первое открытие точки); знак нуля — ноль; «пары» — открытия, где совпал знак у обеих стратегий. Знак разработки — столбец `sharpe` реестра.",
           "Не совпал знак у: " + (", ".join(bad) if bad else "— (совпали все)") + ".", "", *t007]
    return "\n".join(out), nums, table


def t007_block(rows, kmap, loader, kr, attempts):
    """Л35, Т-007: строка по основному правилу — лучшая пара `dv` (обе точки `+dv`) по `mera_pair_k` основного периода: мера, планка, DSR S3 и S4 при N = открытия и N = попытки + открытия; таблица всех
    открытий с пометкой «справочно» у пар без двух `dv`. Возвращает (строки текста, номер пары или None)."""
    if not any(S3.is_dv_pair(r) for r in rows):
        return ["## Основное правило Т-007", "", "Открытых пар, в которых обе точки `+dv`, нет — планка по основному правилу не называется.", ""], None
    num = S3.best_dv_num(rows, kmap)
    a, row = kmap[str(num)][K.MAIN], next(r for r in rows if int(r["num"]) == num)
    dsr = dsr_best(num, rows, loader, kr, attempts)
    n_dv = sum(S3.is_dv_pair(r) for r in rows)
    return ["## Основное правило Т-007: лучшая пара `dv`", "",
            f"Пары, в которых обе точки оканчиваются на `+dv`: {n_dv} из {len(rows)} открытий. Лучшая — открытие {num} (`{row['s3']}`, `{row['s4']}`): мера пары {SV.pc(a['mera_pair_k'])} %, "
            f"планка {int(float(a['planka_k']))} (основной период, `mera_pair_k`, `planka_k`). Пары с `exd`, `dvs`, `runA`, `runB` и без дивидендов показаны, но планки по основному правилу не дают («справочно»; метка «-» — точка без дивидендов); "
            "число при лучшей паре — потолок (выбор по воротам).", "", "```", *S3.ref_lines(rows, kmap), "```", "",
            f"DSR лучшей пары `dv` (открытие {num}); формула и разброс — как в числе 2:", "", "```", *dsr_lines(dsr), "```", ""], num


def parse_nomera(s):
    a, _, b = s.partition("-")
    lo, hi = int(a), int(b or a)
    if lo > hi:
        raise SystemExit(f"--nomera {s}: начало больше конца")
    return set(range(lo, hi + 1))


def cmd_svod_k(path=SV.SVOD, krug=None, nomera=None):
    import chest_lib as CL
    if (krug is None) != (nomera is None):
        raise SystemExit("--krug и --nomera задаются вместе (`--svod --krug N --nomera a-b`)")
    only = parse_nomera(nomera) if nomera else None
    reestr, rows = SV.read_reestr_all(), V.read_rows(V.VOROTA)
    if only is not None and not only <= {int(r["num"]) for r in rows}:
        raise SystemExit(f"--nomera {nomera}: нет таких открытий (есть 1–{len(rows)})")
    text, nums, _ = build_svod_k(reestr, rows, V.read_dop(R.CEL / V.DOP_NAME)[1], K.read_csv_rows(R.CEL / K.NAME), lambda row: L.load_pair(row["num"], row, R.CEL / "vorota"), CL.kr_diss(), only,
                              BD.read_bd(R.CEL / BD.NAME))
    too_long = [x for x in SV.fenced_lines(text) if len(x) > WIDTH]
    if too_long:
        raise SystemExit(f"--svod: строки таблицы шире {WIDTH} знаков: {too_long[:2]}")
    if only is None:
        Path(path).write_text(text, encoding="utf-8")
    print(text)
    print(f"CEL_SVOD.md записан; лучшая пара — открытие {nums['best']}" if only is None else f"круг {krug}: показано {len(only)} открытий; лучшая пара всех открытий — {nums['best']}")
    return nums

"""Л16: сводка круга N (N ≥ 5) — CHEST_KRUG{N}.md целиком из реестра и выходов вариантов; один генератор на все следующие круги (файлов-близнецов нет).
Круги — `chest_lib.circles()`; описание «толкований» круга — `NOTES[N]` (необязательно). Прежние CHEST_KRUG1…4.md пишут свои генераторы (chest_doc*.py), они не менялись.
Чисел от руки нет: таблицы, лучший, счётчик кругов без улучшения и правило остановки — из реестра."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest_doc as CD  # noqa: E402
import chest_doc2 as D2  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_notes67 as N67  # noqa: E402

FIRST = 5                                                 # круги с этого номера пишет этот генератор
STOP_AFTER = 3                                             # карточка: остановка — три круга подряд без улучшения лучшей меры
NOTES = {5: {"date": "05.12.2026 00:47", "interp": [
    "**Толкования карточки (отступления нет, но выбор назван).** (1) № 57, 58, 59: весь отбор (по бумагам: фильтр, резерв, пул 30 лучших; общий — средний / медианный ранг) "
    "при комиссии отбора 1,20 % / 1,60 %; комиссия оценки результата остаётся 0,05 %. (2) № 60, 61: пул общих параметров — вся грубая сетка (сигналы × каждая 3-я комбинация "
    "управления риском: S3 — 472, S4 — 1416 наборов, исполнение — первый элемент сетки, как в № 52), средний / медианный ранг при комиссии отбора 0,80 %. (3) № 62: средний "
    "ранг по отношению суммы дневных net (после комиссии отбора 0,80 %) к модулю просадки на обучении (как № 34, `rank_rr`), пул — 30 лучших по бумагам при той же комиссии. "
    "(4) № 63: среднее позиций 10 наборов с лучшим средним рангом (дробная позиция, как № 29). (5) № 64: отбор по каждой бумаге как в R-040 (фильтр, резерв, голосование 10) "
    "при комиссии отбора 0,80 %. (6) № 65: как OBM-080, но обучение — 2014 … 2021 и одни общие параметры на 2022–2025 (как № 28). (7) № 66: пул — 30 лучших по бумагам по "
    "Шарпу, ранг набора по бумаге — по избыточному Шарпу на обучении (формула и ставка — как в № 40, 41: ряд репозитория, только даты < 1 января Y), свёртка рангов по бумагам — "
    "медиана; комиссия отбора 0,80 %. Способ `rank_medx` — сочетание двух имеющихся (`rankx` и `rank_med`), новой оси в движке нет. Бар на стыке исключён во всех.", ""]}}
NOTES.update(N67.NOTES)                                    # круги 6 и 7 — chest_notes67.py


def ranges(n):
    """Диапазоны номеров кругов 1…n: [(номер круга, наименьший, наибольший номер варианта)]."""
    return [(k, *CL.circle_nums(k)) for k in CL.circles() if k <= n]


def counter(rk, rng):
    """(лучшая мера до последнего круга, лучшая мера последнего круга, число кругов подряд без улучшения лучшей меры на конец). Круг 1 — первый результат (счётчик 0);
    улучшение — строго меньшая мера (> 1e-9); круг без строк пропускается. Те же правила, что `chest_doc4.counter`, диапазоны — из `chest_lib.circles()`."""
    run, cnt, before, last = None, 0, None, None
    for _, a, b in rng:
        m = rk[(rk["num"] >= a) & (rk["num"] <= b)]["mera_pct"]
        if not len(m):
            continue
        last = float(m.min())
        before = run
        if run is None:
            run = last
        elif last < run - 1e-9:
            run, cnt = last, 0
        else:
            cnt += 1
    return before, last, cnt


def complete(n, reestr):
    return all(c.name in set(reestr["name"]) for c in CL.circles()[n]())


def _tables(n, rn):
    L = [f"## Таблица {len(rn)} вариантов круга {n}: показатели (12) и мера", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["мера, %", "планка", "задаёт меру"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"{s}_{k}"], D2.FMT[k]) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x)) for _, x in rn.iterrows()]
    L += CD.table(head, rows)
    L += ["", "Цели: S3 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S3'][k]}" for k in CL.IND) + ". S4 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S4'][k]}" for k in CL.IND) + ".", ""]
    L += ["## Отклонения от цели, % ((значение − цель) / |цель|), Шарп с фактической ставкой (справочно), время", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["S3 Шарп (факт. ставка)", "S4 Шарп (факт. ставка)", "время, с"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"dev_{s}_{k}"], 1) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["S3_sharpe_fact"]), CD.f(x["S4_sharpe_fact"]), CD.f(x["seconds"], 1)) for _, x in rn.iterrows()]
    return L + CD.table(head, rows) + _times(rn)


def _times(rn):
    """Стенное время групп вариантов с общим отбором (варианты с равным `sel_key` считаются вместе: у них одно и то же время)."""
    allc, g = CL.all_cfgs(), {}
    for _, x in rn.iterrows():
        g.setdefault(allc[x["name"]].sel_key(), []).append((x["name"], float(x["seconds"])))
    parts = [f"{', '.join(n for n, _ in v)} — {v[0][1]:.0f} с" for v in g.values()]
    tot = sum(v[0][1] for v in g.values())
    return ["", f"Время: стенное время групп вариантов с общим отбором по бумагам, 2 процесса; групп {len(g)}, сумма {tot:.0f} с ({tot / 60:.1f} мин): " + "; ".join(parts) + ".", ""]


def _top5(rk, N):
    t = rk.sort_values(["mera_pct", "num"]).head(5)
    L = [f"## Сквозная таблица: лучшие 5 из {N}", "",
         "Строки «-zap» (попытки 37, 38 — режим «как в заплате» для сверки) в сквозную таблицу и в выбор лучшего не входят (`chest_lib.best`).", ""]
    head = ["место", "№", "имя", "круг", "мера, %", "планка", "задаёт меру", "S3 Шарп / доходн. / экспозиция", "S4 Шарп / доходн. / экспозиция"]
    rows = [(i, x["num"], x["name"], CL.circle_of(int(x["num"])), CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x),
             " / ".join(CD.f(x[f"S3_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")), " / ".join(CD.f(x[f"S4_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")))
            for i, (_, x) in enumerate(t.iterrows(), 1)]
    return L + CD.table(head, rows) + [""]


def _verdict(n, r, rk):
    b, allc = CL.best(rk), CL.all_cfgs()
    before, last, cnt = counter(rk, ranges(n))
    zap = r[r["name"].str.endswith("-zap")]
    sizes = [len(CL.circles()[k]()) for k in CL.circles() if k <= n]
    stop = b["mera_pct"] <= 5 or cnt >= STOP_AFTER
    lastk = ", ".join(str(k) for k in range(n - STOP_AFTER + 1, n + 1))
    if b["mera_pct"] <= 5:
        why = "мера ≤ 5 % достигнута"
    elif cnt >= STOP_AFTER:
        why = f"три круга подряд без улучшения лучшей меры (круги {lastk})"
    else:
        ahead = NOTES.get(n, {}).get("next")                                      # круг, уже объявленный в карточке до счёта (круг 6 → 7): свои слова
        why = (f"условие остановки не выполнено ({f'круг {n} улучшил лучшую меру, счётчик сброшен' if last < before - 1e-9 else f'круг {n} не улучшил лучшую меру; кругов подряд без улучшения {cnt} из {STOP_AFTER} нужных'}); "
               + (ahead["why"] if ahead else f"по правилу карточки можно объявить круг {n + 1} (до его счёта) — в круге {n} это не делалось"))
    nxt = [ahead["par"] if ahead else f"**Следующий круг ({n + 1}).** Сетка — в `CHEST_KARTOCHKA.md` (до счёта), функция `krug{n + 1}` и строка в `chest_lib.circles()`; затем "
           f"`python3 scripts/trend/chest.py --run krug{n + 1}`, `--itog`, `--report`, `--check`.", ""] if not stop else []
    return [f"**Число попыток N = {len(r)}**: нумерованные варианты ({int(rk['num'].nunique())} строк реестра) и строки «-zap» круга 1 ({', '.join(zap['name'])}), "
            f"которые считаются попытками 37 и 38 (в реестре остались под номерами 1 и 2). Счёт: {' + '.join(str(x) for x in sizes)} + {len(zap)} = {sum(sizes) + len(zap)}.", "",
            f"**Лучший из {len(r)}: {b['name']} (№ {int(b['num'])}, круг {CL.circle_of(int(b['num']))})**, мера {b['mera_pct']:.1f} %, планка: "
            f"{D2.PL[int(b['planka'])] if b['planka'] else 'ни одна'}; меру задаёт {D2.worst_txt(b)}. Конфигурация: {allc[b['name']].describe()}.", "",
            f"Лучшая мера до круга {n}: {before:.1f} %; лучшая мера круга {n}: {last:.1f} %; "
            f"{f'круг {n} улучшил лучшую меру' if last < before - 1e-9 else f'круг {n} не улучшил лучшую меру'}. **Кругов подряд без улучшения лучшей меры — {cnt}** "
            f"(круг 1 — первый результат; для остановки нужно {STOP_AFTER}). **Правило остановки: {'остановка' if stop else 'продолжение'} — {why}.** "
            "Итог по лучшему из всех — `CHEST_ITOG.md`.", ""] + nxt


def krug_md(n, reestr=None):
    """Текст CHEST_KRUG{n}.md (n ≥ 5): реестр обрезается по номерам кругов 1…n — позднейшие круги этот текст не меняют."""
    r = CL.read_reestr() if reestr is None else reestr
    lo, hi = CL.circle_nums(n)
    r = r[r["num"] <= hi]
    rk = r[~r["name"].str.endswith("-zap") & (r["num"] > 0)]
    rn = rk[rk["num"] >= lo].sort_values("num")
    prev = CL.circle_nums(n - 1)[1]
    note = NOTES.get(n, {})
    L = [f"# CHEST_KRUG{n} — круг {n}: честный отбор параметров A (S3, S4), Т-003", ""]
    L += [f"Статус: **потолок** — выбор лучшего варианта по мере на оцениваемых годах 2022–2025; числа в диссертацию не идут. Правило, цели и сетка круга {n} — "
          f"`CHEST_KARTOCHKA.md` (не менялись; круг {n} объявлен {note.get('date', 'до счёта')} до счёта). Только подход A, S3 и S4, дневной ТФ. Параметры года Y — только по барам с датой "
          f"< 1 января Y (бар на стыке исключён); данные позже 27.02.2026 не читались. Варианты 1–{prev} не пересчитывались (sha выходов те же), реестр "
          f"{'дописан' if complete(n, r) else 'будет дописан'} строками № {lo}–{hi}.", ""]
    L += note.get("interp", [])
    if not complete(n, r):
        return "\n".join(L + [f"Варианты круга {n} ещё не посчитаны (`chest.py --run krug{n}`).", ""]) + "\n"
    return "\n".join(L + _tables(n, rn) + _top5(rk, len(r)) + _verdict(n, r, rk)) + "\n"


def write_all():
    """Пишет CHEST_KRUG{n}.md для всех кругов n ≥ 5; у ещё не посчитанного — заголовок и «толкования» (запись до счёта)."""
    r = CL.read_reestr()
    for n in CL.circles():
        if n >= FIRST:
            (CD.TREND / f"CHEST_KRUG{n}.md").write_text(krug_md(n, r))
    return 0


if __name__ == "__main__":
    t = pd.DataFrame({"num": [1, 25, 39, 49, 57], "mera_pct": [100.0, 100.0, 100.0, 90.0, 95.0]})
    rg = [(1, 1, 24), (2, 25, 36), (3, 39, 48), (4, 49, 56), (5, 57, 66)]
    assert counter(t, rg) == (90.0, 95.0, 1) and counter(t.assign(mera_pct=[100.0, 100.0, 100.0, 90.0, 80.0]), rg) == (90.0, 80.0, 0)
    assert counter(t.iloc[:4], rg[:4]) == (100.0, 90.0, 0)
    print("OK")

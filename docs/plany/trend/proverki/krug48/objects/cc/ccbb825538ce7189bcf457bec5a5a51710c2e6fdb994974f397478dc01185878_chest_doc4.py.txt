"""Л15: текст CHEST_KRUG4.md целиком из реестра, выходов вариантов и chest/krug4/meta_past.csv. Чисел от руки нет."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest_doc as CD  # noqa: E402
import chest_doc2 as D2  # noqa: E402
import chest_lib as CL  # noqa: E402

K4 = CL.OUT / "krug4"
CIRCLES = (("круг 1", 1, 24), ("круг 2", 25, 36), ("круг 3", 39, 48), ("круг 4", 49, 56))
N_TOTAL = 56


def circle_of(num):
    return next(n for n, a, b in CIRCLES if a <= num <= b)


def counter(rk):
    """(лучшая мера до последнего круга, лучшая мера последнего круга, число кругов подряд без улучшения лучшей меры на конец). Круг 1 — первый результат
    (счётчик 0); улучшение — строго меньшая мера (> 1e-9); круг без строк пропускается."""
    run, cnt, before, last = None, 0, None, None
    for _, a, b in CIRCLES:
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


def interpretations():
    return ["**Толкования карточки (отступления нет, но выбор назван).** (1) № 49 META-040: правило выбирается отдельно для S3 и для S4 (у стратегий разные позиции); "
            "Шарп правила на прошлом — торговый (net после комиссии 0,05 %, без вычета ставки), портфель с равными весами по 17 бумагам, день без бара — ноль (`a_itog_lib.ew_net`), "
            "один Шарп по склеенному ряду 2019 … Y−1; для Y = 2022 прошлое — 2019–2021 (три года), для 2025 — 2019–2024. Позиции правил на 2019–2021 считает тот же движок "
            "(`chest_run.run_group`, годы Y = 2019, 2020, 2021; окно обучения правила — по барам < 1 января Y, в O3 — три года до Y), на 2022–2025 берутся уже посчитанные "
            "выходы правил (sha сверены с манифестами). Ничья Шарпов — правило раньше в списке карточки (R-040, O3-040, OB-040, UZ-040, VSE-SR). Смена правила на стыке лет "
            "платит комиссию через Δпозиции склеенного ряда бумаги. (2) № 50: один набор с лучшим средним рангом, ансамбля нет. (3) № 51: позиция бумаги = ½ позиции OB-040 + "
            "½ позиции VSE-SR (дробная; доходность до комиссии линейна по позиции, комиссия считается по смеси). (4) № 52: пул общих параметров — вся грубая сетка (сигналы × "
            "каждая 3-я комбинация управления риском: S3 — 472, S4 — 1416 наборов), исполнение — первый элемент сетки (как в LIT и VSE); дальше как OB-040 (средний ранг Шарпа "
            "обучения, голосование 10). (5) № 53, 54: весь отбор (по бумагам и средний ранг) при комиссии отбора 0,20 % / 0,80 %. (6) № 55: пул и отбор при комиссии "
            "0,80 %, медианный ранг. (7) № 56: среднее позиций 30 наборов с лучшим средним рангом.", ""]


def _meta_tables():
    t = pd.read_csv(K4 / "meta_past.csv")
    L = ["## META-040: выбранное правило по годам и Шарпы пяти правил на прошлом", "",
         "Шарп — торговый, портфель с равными весами по 17 бумагам, net после комиссии 0,05 %, годы 2019 … Y−1 одним рядом (`chest/krug4/meta_past.csv`). "
         "Выбранное правило выделено **жирным**.", ""]
    for s in CL.STRATS:
        piv = t[t["strategy"] == s].pivot(index="test_year", columns="rule", values="sharpe_past")
        ch = t[(t["strategy"] == s) & (t["chosen"] == 1)].set_index("test_year")["rule"]
        nd = t[(t["strategy"] == s) & (t["rule"] == CL.META_RULES[0])].set_index("test_year")["n_days"]
        rows = [(f"{s}: {Y}", f"2019 … {Y - 1}", int(nd[Y]), *[(f"**{CD.f(piv.loc[Y, n])}**" if ch[Y] == n else CD.f(piv.loc[Y, n])) for n in CL.META_RULES], ch[Y])
                for Y in piv.index]
        L += CD.table(["страт.: год Y", "прошлое", "дней"] + list(CL.META_RULES) + ["выбрано"], rows) + [""]
    return L


def _tables(r4):
    L = ["## Таблица 8 вариантов круга 4: показатели (12) и мера", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["мера, %", "планка", "задаёт меру"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"{s}_{k}"], D2.FMT[k]) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x)) for _, x in r4.iterrows()]
    L += CD.table(head, rows)
    L += ["", "Цели: S3 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S3'][k]}" for k in CL.IND) + ". S4 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S4'][k]}" for k in CL.IND) + ".", ""]
    L += ["## Отклонения от цели, % ((значение − цель) / |цель|), Шарп с фактической ставкой (справочно), время", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["S3 Шарп (факт. ставка)", "S4 Шарп (факт. ставка)", "время, с"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"dev_{s}_{k}"], 1) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["S3_sharpe_fact"]), CD.f(x["S4_sharpe_fact"]), CD.f(x["seconds"], 1)) for _, x in r4.iterrows()]
    L += CD.table(head, rows)
    allc = CL.all_cfgs()
    g = {}
    for _, x in r4.iterrows():
        if not allc[x["name"]].derived:
            g.setdefault(allc[x["name"]].sel_key(), x["seconds"])
    der = {x["name"]: x["seconds"] for _, x in r4.iterrows() if allc[x["name"]].derived}
    L += ["", f"Время: стенное время группы вариантов с общим отбором по бумагам, 2 процесса (№ 50 и № 56 делят отбор с OB-040 и считаются вместе, № 54 и № 55 — вместе; "
          f"№ 52, № 53 — свои); групп {len(g)}, сумма {sum(g.values()):.0f} с ({sum(g.values()) / 60:.1f} мин). № 49 (META-040: пять правил на 2019–2021 и сборка) — "
          f"{der.get('META-040', 0):.0f} с, № 51 (OBSH-040: сборка из готовых выходов) — {der.get('OBSH-040', 0):.0f} с.", ""]
    return L


def _top5(rk):
    t = rk.sort_values(["mera_pct", "num"]).head(5)
    L = [f"## Сквозная таблица: лучшие 5 из {N_TOTAL}", ""]
    head = ["место", "№", "имя", "круг", "мера, %", "планка", "задаёт меру", "S3 Шарп / доходн. / экспозиция", "S4 Шарп / доходн. / экспозиция"]
    rows = [(i, x["num"], x["name"], circle_of(x["num"]), CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x),
             " / ".join(CD.f(x[f"S3_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")), " / ".join(CD.f(x[f"S4_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")))
            for i, (_, x) in enumerate(t.iterrows(), 1)]
    return L + CD.table(head, rows) + [""]


def _verdict(r, rk):
    b = CL.best(rk)
    before, last, cnt = counter(rk)
    zap = r[r["name"].str.endswith("-zap")]
    allc = CL.all_cfgs()
    stop = b["mera_pct"] <= 5 or cnt >= 3
    why = ("мера ≤ 5 % достигнута" if b["mera_pct"] <= 5 else f"три круга подряд без улучшения лучшей меры (круги 2, 3, 4)" if cnt >= 3
           else f"условие остановки не выполнено ({'круг 4 улучшил лучшую меру, счётчик сброшен' if last < before - 1e-9 else 'кругов без улучшения меньше трёх'}); "
                "по правилу карточки можно объявить следующий круг (до его счёта) — в круге 4 это не делалось")
    return [f"**Число попыток N = {len(r)}**: нумерованные варианты № 1–36, 39–56 ({int(rk['num'].nunique())} строк реестра) и строки «-zap» круга 1 ({', '.join(zap['name'])}), "
            f"которые считаются попытками 37 и 38 (в реестре остались под номерами 1 и 2). Счёт: 24 + 12 + 2 + 10 + 8 = {24 + 12 + 2 + 10 + 8}.", "",
            f"**Лучший из {len(r)}: {b['name']} (№ {int(b['num'])}, {circle_of(int(b['num']))})**, мера {b['mera_pct']:.1f} %, планка: "
            f"{D2.PL[int(b['planka'])] if b['planka'] else 'ни одна'}; меру задаёт {D2.worst_txt(b)}. Конфигурация: {allc[b['name']].describe()}.", "",
            f"Лучшая мера до круга 4: {before:.1f} %; лучшая мера круга 4: {last:.1f} %; "
            f"{'круг 4 улучшил лучшую меру' if last < before - 1e-9 else 'круг 4 не улучшил лучшую меру'}. **Кругов подряд без улучшения лучшей меры — {cnt}** "
            f"(круг 1 — первый результат; для остановки нужно три). **Правило остановки: {'остановка' if stop else 'продолжение'} — {why}.** "
            "Итог по лучшему из всех — `CHEST_ITOG.md`.", ""]


def krug4_md(reestr=None):
    r = CL.read_reestr() if reestr is None else reestr
    r = r[r["num"] <= 56]                                                                  # круг 5 (№ 57–66) — в CHEST_KRUG5.md (chest_krug.py); этот текст не меняется
    rk = r[~r["name"].str.endswith("-zap") & (r["num"] > 0)]
    r4 = rk[rk["num"] >= 49].sort_values("num")
    L = ["# CHEST_KRUG4 — круг 4: честный отбор параметров A (S3, S4), Т-003", ""]
    L += ["Статус: **потолок** — выбор лучшего варианта по мере на оцениваемых годах 2022–2025; числа в диссертацию не идут. Правило, цели и сетка круга 4 — "
          "`CHEST_KARTOCHKA.md` (не менялись; круг 4 объявлен 05.12.2026 00:08 до счёта). Только подход A, S3 и S4, дневной ТФ. Параметры года Y — только по барам с датой "
          "< 1 января Y (бар на стыке исключён); данные позже 27.02.2026 не читались. Варианты 1–48 не пересчитывались (sha выходов те же), реестр дописан строками № 49–56.", ""]
    L += interpretations()
    if len(r4) != 8:
        return "\n".join(L + ["Варианты круга 4 ещё не посчитаны (`chest.py --run krug4`).", ""]) + "\n"
    L += _meta_tables()
    L += _tables(r4)
    L += _top5(rk)
    L += _verdict(r, rk)
    return "\n".join(L) + "\n"


def write_all():
    (CD.TREND / "CHEST_KRUG4.md").write_text(krug4_md())
    return 0


if __name__ == "__main__":
    rows = pd.DataFrame({"num": [1, 25, 39, 49], "mera_pct": [100.0, 100.0, 100.0, 100.0]})
    assert counter(rows) == (100.0, 100.0, 3)
    assert counter(rows.assign(mera_pct=[100.0, 100.0, 100.0, 90.0])) == (100.0, 90.0, 0)
    assert circle_of(56) == "круг 4" and circle_of(36) == "круг 2"
    print("OK")

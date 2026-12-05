"""M7, таблица 5: сдвиг параметров на один шаг сетки. Для каждого параметра конфигурации (ступень сигнала sig, управления
позицией rm, слоя исполнения ex) и каждого направления все конфигурации ансамбля на всех бумагах и датах переотбора
заменяются соседними; позиции — большинством голосов из кэша (M.golos), как у движка. Отбор не повторяется и данных отбора
не читает: берётся карта выбора варианта (части прогона) и позиции кэша.
Соседи (толкование, ↺ в M7_OTCHET.md): числовой параметр — следующее и предыдущее значение по возрастанию среди конфигураций
ступени, у которых все ОСТАЛЬНЫЕ поля равны; соседа нет (край сетки, поле не задано у этой ветки управления) — конфигурация остаётся.
Нечисловой параметр (в том числе bool и поле с None) — «другое значение № k»: k-е из остальных значений по порядку,
если такая конфигурация ступени есть в сетке, иначе остаётся."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

STUPENI = ("sig", "rm", "ex")


def chislovoe(znachenija):
    """Все значения — числа (не bool, не None)."""
    return all(isinstance(z, (int, float, np.integer, np.floating)) and not isinstance(z, (bool, np.bool_)) for z in znachenija)


def _bez(d, pole):
    return tuple(sorted((k, repr(v)) for k, v in d.items() if k != pole))


def sosedi_polya(spisok, pole):
    """{метка: массив len(spisok)} — номер соседней точки ступени при замене поля `pole` (сама точка, если соседа нет).
    Числовое: «+1» и «-1»; нечисловое: «другое значение 1…m−1». Пусто, если поле принимает меньше двух значений."""
    est = [i for i, d in enumerate(spisok) if pole in d]
    znach = [spisok[i][pole] for i in est]
    if len({repr(z) for z in znach}) < 2:
        return {}
    grupp = {}
    for i in est:
        grupp.setdefault(_bez(spisok[i], pole), []).append(i)
    n = len(spisok)
    if chislovoe(znach):
        up, dn = np.arange(n), np.arange(n)
        for g in grupp.values():
            g = sorted(g, key=lambda i: spisok[i][pole])
            for a, b in zip(g[:-1], g[1:]):
                up[a], dn[b] = b, a
        return {"+1": up, "-1": dn}
    vse = sorted({repr(z) for z in znach})
    res = {f"другое значение {k}": np.arange(n) for k in range(1, len(vse))}
    for g in grupp.values():
        po_znach = {repr(spisok[i][pole]): i for i in g}
        for i in g:
            drugie = [u for u in vse if u != repr(spisok[i][pole])]
            for k, u in enumerate(drugie, 1):
                if u in po_znach:
                    res[f"другое значение {k}"][i] = po_znach[u]
    return res


def spisok_sdvigov(opisanie):
    """[(ступень, поле, метка, массив соседей)] по описанию сетки (sig, rm, ex): списки словарей."""
    rows = []
    for st, spisok in zip(STUPENI, opisanie):
        for pole in sorted({k for d in spisok for k in d}):
            rows += [(st, pole, m, nb) for m, nb in sosedi_polya(spisok, pole).items()]
    return rows


def zamenit(cfgs, razmery, stupen, nb):
    """Номера конфигураций cfgs с заменой точки ступени stupen (0 sig, 1 rm, 2 ex) на соседнюю nb[точка]."""
    n1, n2, n3 = razmery
    c = np.asarray(cfgs, dtype=np.int64)
    i, j, k = c // (n2 * n3), (c // n3) % n2, c % n3
    if stupen == 0:
        i = nb[i]
    elif stupen == 1:
        j = nb[j]
    else:
        k = nb[k]
    return (i * n2 + j) * n3 + k


def pozicii_s_zamenoj(kesh, vid, s, karta, zamena):
    """({бумага: (i0, позиции)}, [число записей ансамбля, число заменённых]) при замене конфигураций функцией zamena(cfgs) →
    новые cfgs; окна голосования [дата переотбора, следующая) в пределах вида (до его даты)."""
    itog, vsego, izm = {}, 0, 0
    for t, zapisi in karta.items():
        daty, n = kesh.daty(t), vid.dlina(t)
        iT = [data_v_indeks(daty, pd.Timestamp(d)) for d, _ in zapisi]
        i0 = iT[0]
        p = np.zeros(max(n - i0, 0), dtype=np.int8)
        pos, index = kesh.poz(s, t)
        for k, (_, cfgs) in enumerate(zapisi):
            a, b = iT[k], min(iT[k + 1] if k + 1 < len(iT) else n, n)
            if not cfgs or b <= a:
                continue
            novye = np.asarray(zamena(cfgs))
            vsego += len(cfgs)
            izm += int((novye != np.asarray(cfgs)).sum())
            p[a - i0:b - i0] = M.golos(pos[[int(index[c]) for c in novye], a:b])
        itog[t] = (i0, p)
    return itog, (vsego, izm)


def sverit_bazu(kesh, vid, s, karta, itog):
    """Позиции, собранные по карте выбора без замены, совпадают с позициями части (карта и позиции согласованы)."""
    sobrano, (vsego, izm) = pozicii_s_zamenoj(kesh, vid, s, karta, lambda c: c)
    for t, (i0, p) in V.obrezat(vid, itog).items():
        if i0 != sobrano[t][0] or not np.array_equal(p, sobrano[t][1]):
            raise V.OtkazVarianta(f"{t}: позиции по карте выбора не совпадают с позициями части")
    return vsego


def stroki_sdvigov(kesh, vid, s, karta, rf, konec, goda, sdvigi=None):
    """Строки таблицы 5 (по одной на параметр и направление): ступень, параметр, направление, доля заменённых, шесть показателей,
    число входов. `sdvigi` — список (ступень, поле, метка, массив) (по умолчанию из описания сетки кэша)."""
    razm = kesh.razmer(s)
    sdvigi = spisok_sdvigov(kesh.opisanie(s)) if sdvigi is None else sdvigi
    rows = []
    for st, pole, metka, nb in sdvigi:
        k = STUPENI.index(st)
        itog, (vsego, izm) = pozicii_s_zamenoj(kesh, vid, s, karta, lambda c, k=k, nb=nb: zamenit(c, razm, k, nb))
        z = R.pokazateli_perioda(M.tablica_pozicij(vid, itog, V.STRAT_IMYA[s], "variant"), rf, konec, goda)
        rows.append({"tip": "sdvig", "stupen": st, "parametr": f"{st}.{pole}", "napravlenie": metka,
                     "dolya_zamenennyh": izm / vsego if vsego else 0.0, **{k2: z[k2] for k2 in M.POKAZ},
                     "vhodov_vsego": z["vhodov_vsego"]})
    return rows


def svodka(rows):
    """Строка сводки по сдвигам с долей заменённых > 0: медиана, минимум, максимум Шарпа, доля сдвигов с Шарпом выше нуля,
    число сдвигов и число сдвигов без единой замены (в сводку не входят: позиции равны исходным)."""
    r = [x for x in rows if x["dolya_zamenennyh"] > 0]
    sh = np.array([x["sharpe_ew"] for x in r])
    return {"tip": "svodka", "chislo_sdvigov": len(r), "chislo_bez_zameny": len(rows) - len(r),
            "sharpe_mediana": float(np.median(sh)) if len(sh) else np.nan,
            "sharpe_min": float(sh.min()) if len(sh) else np.nan,
            "sharpe_max": float(sh.max()) if len(sh) else np.nan,
            "dolya_sharpe_vyshe_nulya": float((sh > 0).mean()) if len(sh) else np.nan}

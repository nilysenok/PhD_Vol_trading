"""s3: своя (предзапись 19:37:37) — честный порядок точки сетки 27 поверх «С + В» (контроль, 17). Стенд — c78 (а) без поправок на R
(выбор по [01.01.2015; T−1]): честный 2,582, точка базы 2,707. Повтор после падения первого запуска на записи журнала (fmt без полей)."""
import sys, time, itertools
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6")
from c111s6_lib import *  # noqa
from c111s6_met import ryadN, shN, sh_skleiki, sohr, zapis  # noqa

SETKA = list(itertools.product((0.5, 0.6, 0.7), (2.5, 3.0, 3.5), (1, 3, 5))); BAZA = (0.6, 3.0, 3); TY = [2018, 2019, 2020, 2021]


def setka_ryady(R, cb, EST):
    out = {}
    for tc in SETKA:
        q, p1, p2 = pravila(R, B17, 17, None, tc)
        if cb:
            p1 = sdvig(q, p1, X_B)
        poz, d, sd = sobrat(q, p1, p2, 17)
        if cb:
            d, sd = za_vychetom(q, poz, sd, EST, True)
        out[tc] = d
    return out


def chestnyj(G, st, a0):
    rp = {tc: ryadN(d, st, (a0, KONEC), B17, 17) for tc, d in G.items()}
    vyb, kus = {}, []
    for T in TY:
        sc = {tc: shN(d, st, a0, "%d-12-31" % (T - 1), B17, 17) for tc, d in G.items()}
        best = max(SETKA, key=lambda k: sc[k]); vyb[T] = (best, sc[best], sc[BAZA])
        x = rp[best]; kus.append(x[(x.index >= pd.Timestamp(T, 1, 1)) & (x.index <= pd.Timestamp(T, 12, 31))])
    zad = {tc: sh_skleiki([rp[tc][rp[tc].index >= pd.Timestamp("2018-01-01")]], "2018-01-01", "2021-12-31") for tc in SETKA}
    return sh_skleiki(kus, "2018-01-01", "2021-12-31"), zad[BAZA], vyb, zad


if __name__ == "__main__":
    t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
    zapis("ошибочный прогон: первый запуск s3 (19:40:33) упал на записи журнала после стенда c78 (числа стенда 2,582 / 2,707 напечатаны); "
          "чисел своей не было", "ошибка")
    R = rynok47(); st = R["stavka"]; B47 = sorted(R["bumagi"]); d60, r0 = den61(R); EST = spred(R, B47)
    G0 = setka_ryady(R, False, EST)
    sh, sb, vyb, zad = chestnyj(G0, st, R15)
    print("СТЕНД c78 (а) на R без поправок: честный %.3f; точка базы %.3f; доля %.3f; выбор %s; сетка 2015–2021 %.3f…%.3f" % (
        sh, sb, sh / sb, {T: v[0] for T, v in vyb.items()}, min(shN(d, st, R15, KONEC, B17, 17) for d in G0.values()),
        max(shN(d, st, R15, KONEC, B17, 17) for d in G0.values())), flush=True)
    zapis("пересчёт известного (стенд c78 п. 1а, 27 точек сетки на R без поправок): честный %.3f, точка базы %.3f (c78 2,582 / 2,707)" % (sh, sb),
          "пересчёт")
    G = setka_ryady(R, True, EST)
    sh2, sb2, vyb2, zad2 = chestnyj(G, st, r0)
    shR = {tc: shN(d, st, r0, KONEC, B17, 17) for tc, d in G.items()}
    print("СВОЯ С+В, выбор по [02.04.2015; T−1]: %s" % "; ".join("%d → %s (Ш окна %.3f, база %.3f)" % (T, *v) for T, v in vyb2.items()), flush=True)
    print("СВОЯ склейка 2018–2021: честный %.3f; точка базы С+В %.3f; доля %.3f; лучшая задним числом %s %.3f; место базы %d из 27; "
          "сетка С+В на R' %.3f…%.3f (база %.3f)" % (sh2, sb2, sh2 / sb2, max(zad2, key=zad2.get), max(zad2.values()),
                                                     1 + sum(v > zad2[BAZA] for v in zad2.values()), min(shR.values()), max(shR.values()),
                                                     shR[BAZA]), flush=True)
    zapis("в поправку (своя, п. 5; за ней 27 прогонов сетки С + В на 17): честный порядок точки сетки поверх «С + В», выбор по Шарпу "
          "[02.04.2015; T−1], склейка 2018–2021: Ш %.3f; точка базы %.3f; доля %.3f" % (sh2, sb2, sh2 / sb2), "точка")
    sohr("s3", {"G0": (sh, sb, vyb), "G": (sh2, sb2, vyb2, zad2, shR)})
    print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))

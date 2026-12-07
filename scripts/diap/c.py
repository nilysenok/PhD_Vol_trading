"""Ц3: командная строка этапа «Ц» (контракт, раздел 2.5).

  python3 scripts/diap/c.py --run C7 [--tolko 1,2] [--processov 3]   прогон карточки на разработке → реестр и печать
  python3 scripts/diap/c.py --vorota <номер строки реестра>             открытие проверки (по пропуску дирижёра)
  python3 scripts/diap/c.py --otchet                                    таблица владельца → `cel/otchet.md`
  python3 scripts/diap/c.py --check                                     печать, git, пересчёт реестра, сверка открытий (git, пересчёт, печать), ворота; код 0/1
  python3 scripts/diap/c.py --dvojniki <карточка> <новая>               размер двойника по точной мере → `kartochki/<новая>_varianty.json`
  python3 scripts/diap/c.py --kandidaty <карточка>[,<ещё>] [--maks 4] [--dopusk <csv>] [--poryadok god_min]   отбор кандидатов к открытию (ничего не пишет)
  python3 scripts/diap/c.py --pechat-vorot                              sha256 файлов уже сделанных открытий → `cel/vorota_pechat.csv` (один раз)
Режим `proverka` вызывается только внутри `--vorota`; остальные команды его не касаются никогда."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvojniki as DJ  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_otchet_dop as DOP  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402


def predupredit_luchshij(reestr, papka_kart=PR.KARTOCHKI, vyvod=None):
    """Карточки реестра с полем `luchshij`: поле игнорируется (правило лучшей пары — константа `PR.PRAVILO_LUCHSHEGO`); по предупреждению
    на карточку в `vyvod` (по умолчанию stderr). Возвращает имена таких карточек."""
    vyvod = vyvod or (lambda t: print(t, file=sys.stderr))
    imena = []
    for im in sorted({r["kartochka"] for r in reestr}):
        try:
            kart = PR.chitat_kartochku(im, papka_kart)
        except (OSError, ValueError):
            continue
        if kart.get("luchshij") is not None:
            imena.append(im)
            vyvod(f"предупреждение: поле luchshij карточки {im} игнорируется — правило лучшей пары константа "
                  f"({PR.PRAVILO_LUCHSHEGO['po']} {PR.PRAVILO_LUCHSHEGO['napravlenie']})")
    return imena


def _umolchaniya(papka, imya="umolchaniya.md"):
    """Текст `<papka>/<imya>` (UTF-8; его ведёт дирижёр): `umolchaniya.md` — по умолчанию, `poyasneniya.md` — Ц21а; None, если файла нет
    (для умолчаний отчёт напечатает строку об этом, для пояснений — раздела нет)."""
    put = Path(papka) / imya
    return put.read_text(encoding="utf-8") if put.is_file() else None


def otchet(papka=RE.CEL, papka_kart=PR.KARTOCHKI, **podmeny):
    """Таблица владельца из реестра и `vorota.csv`; записана в `<papka>/otchet.md`, возвращает текст."""
    reestr = RE.chitat(papka)
    predupredit_luchshij(reestr, papka_kart)
    ustoj = RE.chitat_csv(Path(papka) / "ustoj_prosmotry.csv")  # просмотры устойчивости: в N DSR проверки (Ц7а)
    t = OT.tablica(reestr, RE.chitat_csv(VO.put_vorot(papka)), dannye=podmeny.get("dannye"), pokaz=podmeny.get("pokaz"),
                   prosmotry=RE.chitat_prosmotry(papka), ustoj={s: sum(1 for u in ustoj if u.get("strategiya") == s) for s in ("S5", "S6")},
                   prosmotry_proverki=len(RE.chitat_csv(Path(papka) / "prosmotry_proverki.csv")),
                   chitat_dni=DOP.chitat_dni_papki(papka, podmeny.get("dannye"), podmeny.get("puti")),
                   peresch=RE.chitat_csv(SV.put_peresch(papka)), ustoj_stroki=ustoj, chitat_sdelki=DOP.chitat_sdelki_papki(papka),
                   umolchaniya=_umolchaniya(papka), poyasneniya=_umolchaniya(papka, "poyasneniya.md"))
    Path(papka).mkdir(parents=True, exist_ok=True)
    (Path(papka) / "otchet.md").write_text("# Таблица владельца (Ц)\n\n```\n" + t + "```\n", encoding="utf-8")
    return t


def _git_otkrytij(papka, git_show):
    plohie, soob = SV.sverit_s_git(papka, git_show)
    return plohie, "; ".join(soob) or "сверено"


def _peresch_otkrytij(papka, podmeny):
    n = len(RE.chitat_csv(VO.put_vorot(papka)))
    return SV.sverit_peresch(papka, pokaz=podmeny.get("pokaz"), dannye=podmeny.get("dannye"), puti=podmeny.get("puti")), f"пересчитано {n}"


def pechat_vorot(papka=RE.CEL):
    """`--pechat-vorot`: печать файлов открытий, у которых её нет; возвращает номера. Повтор для записанных — `SV.PechatUzheEst`."""
    return SV.pechat_vorot(papka)


def check(papka=RE.CEL, papka_kart=PR.KARTOCHKI, git_show=RE._git_show, **podmeny):
    """(код 0/1, строки вывода): печать цела; прежние строки печати — начало текущих по последнему коммиту; строки текущего `sha_koda`
    пересчитаны без записи (прежний — только печать; ни одной пересчитанной при непустом реестре — код 1); ворота согласованы."""
    vyv = []
    plohie = RE.proverit_pechat(papka)
    vyv.append("печать реестра: " + ("цела" if not plohie else "НЕ ЦЕЛА: " + "; ".join(plohie[:5])))
    if not plohie:
        p2, svereno, tolko = PR.sverit_reestr(papka, papka_kart=papka_kart, **podmeny)
        plohie += p2
        vyv.append(f"реестр: пересчитано и сверено {svereno}, только печать (прежний sha_koda) {tolko}" +
                   ("" if not p2 else "; РАСХОЖДЕНИЯ: " + "; ".join(p2[:5])))
        if svereno == 0 and (svereno + tolko) > 0:
            plohie.append("ни одна строка не пересчитана")
            vyv.append("РЕЕСТР НЕ ПЕРЕСЧИТАН: ни одной строки с текущим sha_koda — код менялся, пересчитайте `--run` и повторите `--check`")
    pg, soob = RE.sverit_s_git(papka, git_show)
    plohie += pg
    vyv.append("печать и последний коммит: " + (soob if not pg else "НЕ СОВПАДАЕТ: " + "; ".join(pg[:5])))
    for nazv, (plohie_o, tekst) in (("открытия и последний коммит", _git_otkrytij(papka, git_show)),
                                    ("открытия, пересчёт из dni.parquet", _peresch_otkrytij(papka, podmeny)),
                                    ("открытия, печать файлов", (SV.sverit_pechat(papka), "цела"))):
        plohie += plohie_o
        vyv.append(f"{nazv}: " + (tekst if not plohie_o else "НЕ СОВПАДАЕТ: " + "; ".join(plohie_o[:5])))
    p3 = VO.sverit_vorota(papka)
    plohie += p3
    vyv.append("ворота: " + ("согласованы" if not p3 else "НЕ СОГЛАСОВАНЫ: " + "; ".join(p3[:5])))
    return (1 if plohie else 0), vyv


def _argumenty(argv):
    ap = argparse.ArgumentParser(prog="c.py", description="Этап «Ц»: прогон, реестр, ворота, отчёт, двойники, кандидаты")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", metavar="КАРТОЧКА", help="прогон карточки (C7) на разработке")
    g.add_argument("--vorota", type=int, metavar="НОМЕР", help="открытие проверки для строки реестра")
    g.add_argument("--otchet", action="store_true", help="таблица владельца")
    g.add_argument("--check", action="store_true", help="проверка реестра, печати и ворот")
    g.add_argument("--dvojniki", nargs=2, metavar=("КАРТОЧКА", "НОВАЯ"), help="двойники допущенных вариантов карточки (размер по мере)")
    g.add_argument("--kandidaty", metavar="КАРТОЧКИ", help="кандидаты к открытию из карточек двойников (через запятую)")
    g.add_argument("--pechat-vorot", action="store_true", help="печать (sha256) файлов уже сделанных открытий → `cel/vorota_pechat.csv`")
    ap.add_argument("--dopusk", metavar="CSV", help="для --kandidaty: файл `hash_originala,strategiya,dopushchen_d9` (его пишет c_stress.py)")
    ap.add_argument("--poryadok", choices=["god_min"], help="для --kandidaty: порядок по убыванию sh_god_min оригинала (нужен --dopusk); без него — по мере")
    ap.add_argument("--tolko", help="номера вариантов карточки через запятую")
    ap.add_argument("--processov", type=int, default=PR.MAKS_PROCESSOV, help="процессов счёта (не больше 3)")
    ap.add_argument("--maks", type=int, default=4, help="кандидатов на стратегию (по умолчанию 4)")
    return ap.parse_args(argv)


def main(argv=None, papka=RE.CEL, **podmeny):
    a = _argumenty(argv)
    pk = podmeny.pop("papka_kart", PR.KARTOCHKI)
    try:
        if a.run:
            tolko = [int(x) for x in a.tolko.split(",")] if a.tolko else None
            nomera = PR.progon(a.run, tolko=tolko, processov=a.processov, papka=papka, papka_kart=pk, **podmeny)
            print(f"дописано строк реестра: {len(nomera)} {nomera}")
        elif a.vorota is not None:
            z = VO.otkryt(a.vorota, papka=papka, **podmeny)
            print(f"проверка открыта: открытие {z['nomer_otkrytiya']}, {z['strategiya']} {z['hash']}, "
                  f"Шарп V {z['V_sharpe_ew']}, мера V {z['V_mera']}, сверка R {z['sverka_R']}")
        elif a.otchet:
            print(otchet(papka, pk, **podmeny), end="")
        elif a.pechat_vorot:
            print("печать записана для открытий: " + ", ".join(pechat_vorot(papka)))
        elif a.dvojniki or a.kandidaty:
            if a.dvojniki:
                print(DJ.dvojniki(a.dvojniki[0], a.dvojniki[1], papka=papka, papka_kart=pk, **podmeny)["tekst"], end="")
            else:
                print(DJ.kandidaty(a.kandidaty.split(","), maks=a.maks, papka=papka, papka_kart=pk, dopusk=a.dopusk, poryadok=a.poryadok, **podmeny)["tekst"], end="")
        else:
            kod, vyv = check(papka, pk, **podmeny)
            print("\n".join(vyv))
            return kod
    except (VO.OtkazOtkrytiya, OT.OtkazOtcheta) as e:
        print(str(e), file=sys.stderr)
        return 2
    except (SV.PechatUzheEst, DJ.DopuskOtkaz) as e:
        print(f"отказ: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Ц3: командная строка этапа «Ц» (контракт, раздел 2.5).

  python3 scripts/diap/c.py --run C7 [--tolko 1,2] [--processov 3]   прогон карточки на разработке → реестр и печать
  python3 scripts/diap/c.py --vorota <номер строки реестра>             открытие проверки (по пропуску дирижёра)
  python3 scripts/diap/c.py --otchet                                    таблица владельца → `cel/otchet.md`
  python3 scripts/diap/c.py --check                                     печать, пересчёт реестра, согласованность ворот; код 0/1
Режим `proverka` вызывается только внутри `--vorota`; `--run`, `--otchet`, `--check` его не касаются никогда."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402


def pravilo_otcheta(reestr, papka_kart=PR.KARTOCHKI):
    """Правило `luchshij` карточки последней строки реестра; карточки нет или в ней нет правила — None (по умолчанию)."""
    if not reestr:
        return None
    try:
        return PR.chitat_kartochku(reestr[-1]["kartochka"], papka_kart).get("luchshij")
    except (OSError, ValueError):
        return None


def otchet(papka=RE.CEL, papka_kart=PR.KARTOCHKI, **podmeny):
    """Таблица владельца из реестра и `vorota.csv`; записана в `<papka>/otchet.md`, возвращает текст."""
    reestr = RE.chitat(papka)
    t = OT.tablica(reestr, RE.chitat_csv(VO.put_vorot(papka)), pravilo_otcheta(reestr, papka_kart),
                   dannye=podmeny.get("dannye"), pokaz=podmeny.get("pokaz"))
    Path(papka).mkdir(parents=True, exist_ok=True)
    (Path(papka) / "otchet.md").write_text("# Таблица владельца (Ц)\n\n```\n" + t + "```\n", encoding="utf-8")
    return t


def check(papka=RE.CEL, papka_kart=PR.KARTOCHKI, **podmeny):
    """(код 0/1, строки вывода): печать цела; строки реестра пересчитаны без записи (прежний sha_koda — только печать); ворота согласованы."""
    vyv = []
    plohie = RE.proverit_pechat(papka)
    vyv.append("печать реестра: " + ("цела" if not plohie else "НЕ ЦЕЛА: " + "; ".join(plohie[:5])))
    if not plohie:
        p2, svereno, tolko = PR.sverit_reestr(papka, papka_kart=papka_kart, **podmeny)
        plohie += p2
        vyv.append(f"реестр: пересчитано и сверено {svereno}, только печать (прежний sha_koda) {tolko}" +
                   ("" if not p2 else "; РАСХОЖДЕНИЯ: " + "; ".join(p2[:5])))
    p3 = VO.sverit_vorota(papka)
    plohie += p3
    vyv.append("ворота: " + ("согласованы" if not p3 else "НЕ СОГЛАСОВАНЫ: " + "; ".join(p3[:5])))
    return (1 if plohie else 0), vyv


def main(argv=None, papka=RE.CEL, **podmeny):
    ap = argparse.ArgumentParser(prog="c.py", description="Этап «Ц»: прогон, реестр, ворота, отчёт")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", metavar="КАРТОЧКА", help="прогон карточки (C7) на разработке")
    g.add_argument("--vorota", type=int, metavar="НОМЕР", help="открытие проверки для строки реестра")
    g.add_argument("--otchet", action="store_true", help="таблица владельца")
    g.add_argument("--check", action="store_true", help="проверка реестра, печати и ворот")
    ap.add_argument("--tolko", help="номера вариантов карточки через запятую")
    ap.add_argument("--processov", type=int, default=PR.MAKS_PROCESSOV, help="процессов счёта (не больше 3)")
    a = ap.parse_args(argv)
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
        else:
            kod, vyv = check(papka, pk, **podmeny)
            print("\n".join(vyv))
            return kod
    except VO.OtkazOtkrytiya as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

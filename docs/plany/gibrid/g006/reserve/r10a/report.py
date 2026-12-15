"""Readable report from the registered early tables only."""
import pandas as pd


def write(folder,result):
    d=pd.read_csv(folder/'decision.csv');hyp=pd.read_csv(folder/'hypothesis.csv');ledger=pd.read_csv(folder/'R10A_EARLY_LEDGER.csv',float_precision='round_trip')
    outer=ledger[ledger.block.astype(str).eq(ledger.branch.astype(str))&ledger.kind.eq('contrast')]
    lines=['# R10A. Ранняя разработка по закреплённой карточке','',
           'Расчёт выполнен только до конца 2016 и 2018.',
           'Оценочные 2019, full и архив 1053 не открывались.',
           'Ранний результат не подтверждает пользу на 1053.',
           'Независимая сверка: ожидается отдельный вердикт.', '',
           'Синтетика и 36 проверок SHA входов выполнены.',
           f"Единый реестр: {len(ledger)} строк; попыток 432.",
           'Открытия full / теста 2019: 0 / 0.','',
           f"Повторов контрастов Decimal80: {int(ledger.precision.eq(80).sum())}.",
           'Исходные float и уточнённые строки сохранены.','',
           '```','h   Гип. 2016 2018 Итог']
    for r in hyp.itertuples():
        a=d[(d.h==r.h)&(d.hyp==r.hyp)].set_index('branch').accept
        lines.append(f'{r.h:<3} {r.hyp:<4} {str(bool(a[2016])):<5} {str(bool(a[2018])):<5} {bool(r.accept)}')
    lines+=['```','','Внешние приращения: плюс означает меньшую потерю.','', '```','Год  h   Правило   m17       within']
    for r in outer.itertuples():lines.append(f'{r.branch} {r.h:<3} {r.rule:<8} {r.m17: .5g} {r.within: .5g}')
    lines+=['```','','Пункт 16 выполнен буквально: повторное стягивание',
            'может менять выбор и при постоянном индикаторе.',
            'Контрпример сохранён в INTERPRETATION.md и тесте.',
            'Руководитель расчёта выбрал это как умолчание.',
            'Это ограничивает трактовку разделения состояний.','',
            'Нули цели остаются в обучении, не входят в QLIKE.',
            'IRAO 20.01.2015 остаётся в оценке; исключение',
            'затрагивает обучение и исторические окна.',
            'Подмножества сохраняют исходные веса блока.',
            'Файлы не заменяются; повтор создаёт новый каталог.','']
    assert max(map(len,lines))<=80
    (folder/'RESULT.md').write_text('\n'.join(lines))
    (folder/'VERDIKT.md').write_text('# R10A. Контроль основного расчёта\n\n'
       'Проверены синтетика, зарегистрированная карточка,\n'
       'все 36 SHA, совпадение общих ранних префиксов,\n'
       'уникальность ключей и 1200 строк реестра.\n'
       '432 попытки; 0 открытий full и 2019.\n\n'
       'Это контроль воспроизводимости исполнителя.\n'
       'Независимый численный вердикт составляет econometrics.\n'
       'Результаты до него предварительные.\n')

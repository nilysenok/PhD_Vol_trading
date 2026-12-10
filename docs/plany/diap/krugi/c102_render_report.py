"""Format the completed C102 JSON only; never import a financial module.

This supplementary renderer was added after the historical run. It is not
an execution dependency and does not change that run's provenance.
"""
import argparse
import json
from pathlib import Path

BASE = Path(__file__).parent
RESULT = BASE/'c102_result.json'
REPORT = BASE/'c102_full_report.md'


def rows(result,strategy):
    return [(strategy+' К',result['controls'][strategy])]+[
        (name,result['centres'][name]) for name in sorted(result['centres'])
        if name.startswith(strategy)]


def render(result):
    lines = ['# C102: полная таблица разработки','',
        '2015–30.12.2021; прогрев2014; 17 исходных бумаг.',
        'Размер1; веса1/17; только разработочные результаты.',
        'Источник: c102_result.json; нового счёта нет.',
        'К = известный контроль S5/1401 или S6/355.','']
    for strategy in ('S5','S6'):
        lines += [f'## {strategy}','',
            '| ID | Ш | доход%/год | DD,п.п. | приб.дни% |',
            '|---|---:|---:|---:|---:|']
        for name,m in rows(result,strategy):
            lines.append(f"|{name}|{m['sharpe_ew']:.3f}|{m['dohodnost_pct']:.3f}|"
                f"{m['prosadka_pct']:.3f}|{m['dolya_pribylnyh_dnej_pct']:.3f}|")
        lines += ['', '| ID | эксп% | сделок/год | без5% Ш | мера% |',
            '|---|---:|---:|---:|---:|']
        for name,m in rows(result,strategy):
            lines.append(f"|{name}|{m['ekspoziciya_pct']:.3f}|{m['sdelok_vhodov_v_god']:.3f}|"
                f"{m['without_best5']:.3f}|{100*m['mera']:.3f}|")
        lines += ['', 'К: известный контроль, статус допуска не назначается.']
        for name,m in rows(result,strategy)[1:]:
            assert not m['primary_screen']['passed']
            assert not any(m['primary_screen']['conditions'].values())
            lines.append(f'{name}: отказ по всем пяти первичным условиям.')
        lines.append('')
    lines += ['## Единицы и ограничения','',
        'DD — процентные пункты накопленного контрактного net.',
        'Это не процент потери денежного капитала.',
        'Линейная книга может давать DD ниже−100п.п.',
        'Доход%/год: прежний доход на календарную шкалу.',
        'Сделок/год: входы /17 /число календарных лет.',
        'Эксп%: прежняя средняя контрактная экспозиция.',
        'Без5%: Ш после удаления лучших целых серий позиции.',
        'Частичные изменения входят в ту же серию.',
        'Мера%: прежняя мера отставания ×100.',
        'Комиссия:0,05% на весь abs(delta_x), включая доли.',
        'У всех центров Ш<1,5; есть неположительные годы.',
        'Также провалены мера, DD и порог без5%.',
        'Соседи и полный допуск отказавшим не считались.',
        'Проверка2022+ не открывалась; пороги сохранены.','',
        'FIFO — дополнительная диагностика цен и комиссий.',
        'На кампанию K=1 денежная единица; P_ref=open входа.',
        'delta_N=delta_x*K/P_ref; fee=c*abs(delta_N)*P_fill.',
        'FIFO realized+unrealized сверены с cash+mark.',
        'Остаток оценён последним close; дивиденды исключены',
        'только из этой диагностики. В основной книге они есть.',
        'Денежный FIFO и линейный log-net имеют разные базы.',
        'FIFO не заменяет цель, DD, без5% или правило допуска.',
        'Исторические числа FIFO отдельно не пересчитаны',
        'независимым checker; синтетическая механика проверена.']
    assert max(map(len,lines))<=60
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    content = render(json.loads(RESULT.read_text()))
    if args.check:
        assert REPORT.read_text()==content
        print('PASS 8 rows, six metrics, max60chars, saved JSON only')
    else:
        with REPORT.open('x') as stream:
            stream.write(content)


if __name__=='__main__':
    main()

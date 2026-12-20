from yinspect import read_book,pair,contrast,compared,publish,archive,a,HALVES,sys,np


def audit(attempt):
    data,w,parts,dates,folder,head,pin,files = read_book(0,attempt)
    rows = []
    for k in 'ABC':
        with archive(76,k) as original:
            w[k] = {'main':{t:original['main_'+t][-len(dates):] for t in a.DAY_FIELDS}}
        rows.extend(pair(w,dates,k+'2','K0'))
        rows.extend(pair(w,dates,k+'2',k))
        with archive(76,k+'2') as old,np.load(folder/(k+'2.npz')) as z:
            assert (z['state']!=old['state']).sum()==dict(A=324,B=945,C=1134)[k]
    report = ['# Y0 · календарь 76 · диагностика','[Карточка](CARD0.md) · [сверка](VERIFY0.md). '
              'Деньги в п. п. номинала. Изменения к исходным дополнительным книгам по полным H1.',
              head,compared(rows),contrast(folder,dates,{k+'2':'76'+k+'2' for k in 'ABC'})]
    proof = ['# Проверка Y0',f'Команда `python3 -B y0check.py {attempt}`. SHA-256 результата `{pin}`.',
             'Сверены входы и выходы, пять книг, позиции, издержки и разложение, '
             'состояния и исполнения к PAY173, контрольные К0, К1 и неизменная S4. '
             'Новых поисковых слотов и Шарпов нет.']
    publish(0,files,report,proof)


if __name__=='__main__':
    audit(sys.argv[1])

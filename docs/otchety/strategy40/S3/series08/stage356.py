"""Only the receipt-gated curve loader and the six predeclared presentations."""
from hashlib import sha256
from unittest.mock import patch
import sys
import numpy as np
import flow8
from flow8 import flow3,s
from curve_admit8 import context,freeze,ROLES
import driver8,curve8,screen8


def review(first,data,folder,table):
    import review8
    ev=data['evidence'].copy()
    screens=ev.pop('screens',None)
    text=[review8.verify(first,dict(data,evidence=ev),folder,table)]
    if not screens:
        assert first['number'] not in (356,359)
        return text[0]
    assert set(screens)==set(ROLES)
    arrays={}
    for k in ROLES:
        info=screens[k]
        path=folder/(k+'.npz')
        assert info['sha']==sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as z:
            arrays[k]={name:z[name] for name in z.files}
        scores=info['results']
        assert len(arrays[k]['excluded'])==scores['excluded']
        rows,passed=review8.diagnostic(arrays[k],scores)
        status='совместный плюс' if passed else 'совместного плюса нет'
        text.extend([f'Подача {k}. У RES/X {status}. Охват {info["stats"]}.',
              table(['Пара','Часть','Случаи','Дни','Снижение MSE','Δ приказов по числу различий',
                     'Различия исполнений','Обе покупки','Общие убытки','Δ вал.','Δ чист.',
                     'Худший без года','Худший без имени'],rows),
              table(['Часть','Месяцы','Есть A','Без обучения добавки','Мин. строк','Мин. дней',
                   'Мин. публикаций','Нулевой ранг Z на X','На Q','Влияние дня X','Влияние дня RES−X'],
                   review8.support(scores))])
    for one,other in [('normal','late'),('strict','strict_late'),('clean','clean_late'),
                      ('strict','normal'),('clean','strict'),('strict_late','late'),('clean_late','strict_late')]:
        for first,second in [(one,other),(other,one)]:
            cur,alt=arrays[first],arrays[second]
            assert len(cur['excluded'])==len(alt['excluded'])
            if len(cur['excluded']):
                np.testing.assert_array_equal(cur['excluded'][:,:2],alt['excluded'][:,:2])
            if (one,other) in [('clean','strict'),('clean_late','strict_late')]:
                assert not (arrays[one]['available']&~arrays[other]['available']).any()
            text.extend([f'Изменения RES к X на {first}. Маски {first} и {second}.',
                         table(['Часть','Факт','Возможности','Даты','Δ действий','Δ покупок','Δ чист.'],
                               review8.overlap(cur,alt))])
    return '\n\n'.join(text)


def run(job,n,attempt,screen=curve8.before):
    with context():
        if job=='freeze':
            print(len(freeze(n)))
        elif job=='flow':
            with patch.object(flow3,'previous',flow8.previous),patch.object(flow3,'describe',flow8.describe), \
                 patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',flow8.limits), \
                 patch.object(screen8,'before',screen):
                s.main(n,attempt,driver8.setup)
        else:
            assert job=='audit'
            import audit8
            original=audit8.assess
            def signed(n,attempt):
                outcome,content=original(n,attempt)
                label=f'VERIFY{n}.md'
                content[label]=content[label].replace('audit8.py ',sys.argv[0].split('/')[-1]+' audit ')
                return outcome,content
            with patch.object(audit8,'review_external',review),patch.object(audit8,'assess',signed):
                audit8.main(n,attempt)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])

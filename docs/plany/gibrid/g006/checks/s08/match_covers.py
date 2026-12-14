"""Cross-engine cover comparison using independent metadata output only."""
from compare import index,FOLDER,HERE,SLOTS,load
from collections import Counter


def main():
    source=index(load(FOLDER/'cover_results.csv'))
    audit=index(load(HERE/'cover_matrix.csv'))
    assert list(source)==list(audit)==SLOTS
    differences=[]
    for k,item in audit.items():
        d=source[k]
        assert item['sha']==d['sha256']
        label='unknown' if item['heading']=='unconfirmed' else item['heading']
        assert label==d['title'] and item['month_top']=='True' and d['month']=='1',(k,label,d['title'])
        ys=[float(t) for t in item['later_standard'].split('|') if t]
        if len(ys)!=int(d['later_standard']) or int(d['lower_standard'])!=sum(y>=.5 for y in ys):
            differences.append(k)
        if d['state']=='changed':
            assert d['end']==item['window_end']
            assert set(d['pages'].split('|'))&set(item['window_pages'].split('|'))
    print('MATCH',len(source),'SHA, labels and months',Counter(d['title'] for d in source.values()))
    print('Secondary occurrence differences',differences)


if __name__=='__main__':
    main()

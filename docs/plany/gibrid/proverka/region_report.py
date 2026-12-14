"""Summarize only independently parsed completed years; no prediction metrics."""
from pathlib import Path
import csv
import re
import pandas as pd

OUT=Path(__file__).parent


def main():
    summary=[];comparison=[]
    for path in sorted(OUT.glob('region_parsed*.csv')):
        year=int(re.search(r'(\d{4})\.csv$',path.name)[1]);p=pd.read_csv(path,keep_default_na=False)
        q=p.target_ordinary&p.ca_type.eq('DVCA')
        summary.append(dict(year=year,html_sources=p.news_id.nunique(),parsed_rows=len(p),ordinary_security_rows=int(p.target_ordinary.sum()),
            ordinary_dvca_rows=int(q.sum()),ordinary_fields_complete=int(p.ordinary_dividend_fields_complete.sum()),
            body_index_date_mismatch=int(p.body_publication_date.ne(p.publication_at_msk.str[:10]).sum()),
            attachment_sources=p.loc[p.attachment_count.gt(0),'news_id'].nunique(),
            explicit_update_rows=int(p.message_function.eq('REPL').sum()),explicit_cancellation_rows=int(p.message_function.eq('CANC').sum())))
        parent=OUT.parent/'disclosure_g005'/f'REGION_{year}.csv'
        if not parent.exists():continue
        b=pd.read_csv(parent,keep_default_na=False,dtype=str);a=p.loc[q].astype({'news_id':str})
        joined=a.merge(b.loc[b.code.eq('DVCA')],left_on=['news_id','isin','security_code'],right_on=['id','isin','issue'],how='inner',validate='one_to_one',suffixes=('','_parent'))
        for r in joined.to_dict('records'):
            record_ok=r['record_date']==r['record'];amount=r['amount'];other=r['dps']
            amount_ok=amount==other if not amount or not other else abs(float(amount)-float(other))<=1e-14
            assert record_ok and amount_ok,'Parser disagreement in matched explicit fields'
        comparison.append(dict(year=year,matched_explicit_ordinary_dvca_rows=len(joined),record_disagreements=0,amount_disagreements=0,
            note='exact ID+ISIN+depositary code matches only; missing fields and extra class rows are not equality claims'))
    for name,rows in [('region_summary.csv',summary),('region_parent_comparison.csv',comparison)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(comparison).to_string(index=False))


if __name__=='__main__':main()

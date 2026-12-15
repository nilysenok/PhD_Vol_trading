import unittest
from tables import russian,klass
from scan import urls
class Test(unittest.TestCase):
    def test_domain(self):
        slots=list(urls())
        self.assertEqual(len(slots),52)
        self.assertEqual(len({u for p,k,u in slots}),52)
        self.assertEqual({(p,k) for p,k,u in slots[:48]}, {(m+str(y),code) for m in ['Feb','May','Aug','Nov'] for y in range(14,20) for code in ('ST','SC')})
    def test_geo(self):
        record={'status':'pdf','kind':'SC','period':'Feb15',
                'summary':[[1,'RUSSIA 0 1'],[2,'BANK RUSSIA PREF']],
                'russia':[[2,[(100,[(30,'Additions'),(220,'Deletions')]),(110,[(30,'None'),(220,'BANK'),(260,'RUSSIA'),(305,'PREF')]),(130,[(30,'AMERICAS')])]]]}
        label,rows=russian(record)
        self.assertEqual(label,'text_and_totals')
        self.assertEqual([(r['direction'],r['explicit_class']) for r in rows],[('remove','PREF')])
        record['summary']=[[1,'RUSSIA 1 0']]
        self.assertEqual(russian(record)[0],'inspect')
    def test_unknown(self):
        self.assertEqual(russian({'status':'network_error'})[0],'unknown')
        self.assertEqual(russian({'status':'pdf'})[0],'not_found_in_text')
    def test_class(self):
        self.assertEqual(klass('BANK (RUB)'),'not_explicit')
        self.assertEqual(klass('COMPANY GDR'),'GDR')
        self.assertEqual(klass('MECHEL PREF (RUB)'),'PREF')
        self.assertEqual(klass('ROSTELECOM COMMON (RUB)'),'COMMON')
if __name__=='__main__':unittest.main()

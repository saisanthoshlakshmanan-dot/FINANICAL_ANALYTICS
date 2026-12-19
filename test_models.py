"""Reproducible synthetic smoke tests; synthetic data is never used in the app."""
import unittest
import numpy as np
import pandas as pd
from modules import bank_models as a
from utils import market_data as md

class TestBankModels(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        index=pd.date_range('2023-01-02',periods=200,freq='B',name='Date')
        common=rng.normal(.0004,.01,len(index))
        self.r=pd.DataFrame({b:common+rng.normal(.0002,.015,len(index)) for b in md.BANKS},index=index)
    def test_portfolio(self):
        w,m,_,f=a.portfolios(self.r,cap=.6)
        self.assertTrue(np.allclose(w.sum(axis=1),1))
        self.assertLessEqual(w.max().max(),.600001)
        self.assertGreater(len(f),0)
    def test_ardl(self):
        co,s,_,mult=a.ardl_fit(self.r,'IOB',contemporaneous=False)
        self.assertEqual(s['Observations'],198)
        self.assertEqual(len(mult),3)
        self.assertFalse(any(' L0' in k for k in co.index))
        self.assertIn('Lambda',a.lambda_fit(self.r,'IOB','PNB'))
        self.assertEqual(len(a.ardl_select(self.r,'IOB',3,True)),3)
    def test_trade(self):
        stats,_,pos=a.trade(self.r)
        self.assertEqual(len(stats),12)
        self.assertTrue(all(p.isin([0,1]).all() for p in pos.values()))
    def test_volatility(self):
        chart,est=a.volatility_models(self.r,'IOB')
        self.assertLess(est['Persistence'],1)
        self.assertTrue((chart['GARCH(1,1)']>0).all())
    def test_ml(self):
        tbl,_,tr,te=a.classification(self.r)
        self.assertEqual(len(tbl),12)
        self.assertLess(max(tr),min(te))
        self.assertTrue(tbl.Accuracy.between(0,1).all())
    def test_upload_and_market_columns(self):
        r=md.from_upload((self.r*100).reset_index().to_csv(index=False).encode(),'test.csv','5 Years')
        self.assertTrue(np.allclose(r,self.r))
        cols=pd.MultiIndex.from_product([['Close','Volume'],list(md.TICKERS.values())])
        raw=pd.DataFrame(np.ones((200,8))*100,index=self.r.index,columns=cols)
        self.assertEqual(list(md.close_frame(raw)),md.BANKS)
        self.assertEqual(list(md.close_frame(raw.swaplevel(axis=1))),md.BANKS)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
import pandas as pd
from freight import RateModel, clean
from run import lane_masks, masked, metrics, time_fold


def fixture(n=120):
    
    rng = np.random.default_rng(71)
    origin = rng.integers(0, 3, n)
    dest = (origin + 1) % 3
    d = rng.uniform(90, 1300, n)
    
    return pd.DataFrame({
        'load_id': [f'L{i}' for i in range(n)], 'date': pd.date_range('2025-01-01', periods=n),
        'equipment': np.where(origin==0,'Reefer','Dry Van'), 'pickup': ['ABC'[i] for i in origin],
        'delivery': ['ABC'[i] for i in dest], 'pickup_lat': 40.+origin, 'delivery_lat': 40.+dest,
        'pickup_lon': -92.+origin, 'delivery_lon': -92.+dest, 'distance': d,
        'weight': rng.uniform(9000,43000,n), 'market_index': rng.normal(1,.05,n),
        'quote_signal': rng.normal(2,.1,n), 'posted_rate': 2*d+100})


class ContractTests(unittest.TestCase):
    
    def test_clean_preserves_rows_and_labels(self):
        
        f=fixture()
        f.loc[0,'weight']=-32000
        f.loc[2,'weight']=np.nan
        f.loc[3,'posted_rate']=20000
        b=clean(f)
        self.assertEqual(len(b),len(f))
        self.assertTrue(b.weight.iloc[[0,2]].isna().all())
        self.assertEqual(b.weight_bad.sum(),2)
        self.assertEqual(b.at[3,'posted_rate'],20000)

    def test_required_data_fail_closed(self):
        for col,val in [('load_id','L1'), ('date',pd.NaT), ('distance',0.), ('posted_rate',np.inf)]:
            with self.subTest(col=col):
                f=fixture()
                f.loc[0,col]=val
                with self.assertRaises(ValueError):
                    clean(f)

    def test_no_future_dates_in_fold(self):
        
        f=clean(fixture())
        a,b=time_fold(f,'2025-03-01','2025-04-01')
        self.assertEqual(len(b),31)
        self.assertLess(a.date.max(),b.date.min())
        self.assertFalse(set(a.load_id)&set(b.load_id))

    def test_quote_id_and_target_cannot_change_clean_model_prediction(self):
        
        f=clean(fixture())
        model=RateModel('Calendar + geography').fit(f)
        p=model.predict(f)
        other=f.assign(quote_signal=900.,posted_rate=0.,load_id='not-a-feature')
        np.testing.assert_allclose(p,model.predict(other))

    def test_chart_schema_and_new_city_have_positive_predictions(self):
        
        f=clean(fixture())
        b=masked(f.iloc[:8].copy())
        b['pickup']='Unseen city'
        
        for name in ['Equipment median','Recent-level additive','Boosted trees']:
            with self.subTest(name=name):
                model=RateModel(name).fit(f)
                p=model.predict(b)
                self.assertTrue((np.isfinite(p)&(p>0)).all())
        
        nc,nl=lane_masks(f,b)
        self.assertTrue(nc.all() and nl.all())

    def test_permutation_equivariance_and_train_only_statistics(self):
        
        f=clean(fixture())
        a=f.iloc[:80].copy()
        b=f.iloc[80:].reset_index(drop=True)
        m=RateModel('Recent-level additive').fit(a)
        self.assertEqual(m.design.w0,a.weight.median())
        p=m.predict(b)
        np.testing.assert_allclose(p[::-1],m.predict(b.iloc[::-1].reset_index(drop=True)))

    def test_metrics_keep_outliers_and_bias_direction(self):
        
        m=metrics([100,100,100],[100,100,400])
        self.assertAlmostEqual(m['mae'],100)
        self.assertAlmostEqual(m['bias'],100)
        self.assertEqual(m['median_ae'],0)


if __name__=='__main__':
    unittest.main()

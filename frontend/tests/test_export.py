import importlib.util
import json
import gzip
from pathlib import Path
import tempfile
import unittest
import pandas as pd

spec = importlib.util.spec_from_file_location('export_forecasts', Path(__file__).parents[1] / 'scripts/export_forecasts.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExportTests(unittest.TestCase):
    def test_join_preserves_predictions_and_accounts_for_missing_locations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'monthly_panel').mkdir()
            pd.DataFrame([{'bbl':bbl,'month':pd.Timestamp('2026-09-01'), **{p:0.25 for p in module.PREDICTIONS}}
                          for bbl in ['1000010001','2000010001']]).to_parquet(root/'predictions.parquet')
            pd.DataFrame([{'bbl':'1000010001','pluto_latitude':40.75,'pluto_longitude':-73.98,
                           'pluto_address':'Test <address>','pluto_unitsres':12,'pluto_bct2020':'1000100'}]).to_parquet(root/'pluto.parquet')
            pd.DataFrame([{'bbl':'1000010001','month':pd.Timestamp('2026-09-01').date(),
                           'sr_core_count_12m':5,'rod_initial_count_12m':0,'rod_initial_active_rate_12m':None}]).to_parquet(root/'monthly_panel/2026.parquet')
            (root/'run.json').write_text(json.dumps({'run_label':'Exporter test fixture','predict_month':'2026-09-01'}))
            (root/'tracts.json').write_text(json.dumps({'features':[{'properties':{'area_id':'36061000100'}}]}))
            meta = module.export_forecasts(root/'predictions.parquet', root, root/'run.json', root/'tracts.json', root/'out.json')
            self.assertEqual(meta['unmapped_rows'],1)
            self.assertEqual(meta['unmatched_tract_rows'],0)
            with gzip.open(root/'out.json', 'rt') as stream:
                result=json.load(stream)
            p=dict(zip(result['columns'], result['rows'][0]))
            self.assertEqual(p['tract_id'],'36061000100')
            self.assertEqual(p['pred_sr_core_probability_next_1m'],0.25)
            self.assertIsNone(p['rod_initial_active_rate_12m'])
            self.assertEqual(p['rod_initial_count_12m'],0)
            self.assertIsNone(result['meta']['aggregation'])
            predictions = pd.read_parquet(root/'predictions.parquet')
            predictions.loc[0, 'pred_sr_core_probability_next_1m'] = 1.1
            predictions.to_parquet(root/'predictions.parquet')
            with self.assertRaisesRegex(ValueError, 'Invalid forecast values'):
                module.export_forecasts(root/'predictions.parquet', root, root/'run.json', root/'tracts.json', root/'invalid.json')
            (root/'run.json').write_text(json.dumps({'run_label':'Dummy model','predict_month':'2026-09-01'}))
            with self.assertRaisesRegex(ValueError,'synthetic'):
                module.export_forecasts(root/'predictions.parquet', root, root/'run.json', root/'tracts.json', root/'out.json')

    def test_tract_identifier_conversion(self):
        self.assertEqual(module.tract_id('2000100'),'36005000100')
        self.assertEqual(module.tract_id('3000100'),'36047000100')
        self.assertIsNone(module.tract_id(None))
        self.assertIsNone(module.tract_id('100'))


if __name__ == '__main__':
    unittest.main()

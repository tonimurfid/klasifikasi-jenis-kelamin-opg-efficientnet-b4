"""Check regenerated print assets without model inference or raw datasets."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import tarfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/project/assets/bab6_cetak_20261201'


@unittest.skipUnless((OUT/'verification.json').exists(),'Generate local print assets first')
class PrintAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt=json.loads((OUT/'verification.json').read_text())
        cls.ba=list(csv.DictReader((OUT/'ba_per_seed.csv').read_text().splitlines()))
        cls.history=list(csv.DictReader((OUT/'riwayat_final.csv').read_text().splitlines()))

    def test_all_formats_present(self):
        for name in ['gambar_6_1_ba_skenario','gambar_6_2_gap_ba','kurva_final_fkg_ub_baseline','kurva_final_fkg_ub_selected','kurva_final_iium_baseline']:
            for ext in ('png','svg','pdf'):self.assertGreater((OUT/f'{name}.{ext}').stat().st_size,1000)

    def test_ba_matches_archive(self):
        with tarfile.open(ROOT/'hasil_eksperimen_analisis.tar.gz') as t:
            name=next(n for n in t.getnames() if n.endswith('/per_run.csv'))
            source=list(csv.DictReader(io.StringIO(t.extractfile(name).read().decode())))
        for row in self.ba:
            original=next(x for x in source if all(x[k]==row[k] for k in ('scenario','configuration','seed')))
            self.assertEqual(row['balanced_accuracy'],original['balanced_accuracy'])
        self.assertEqual(len(self.ba),24)

    def test_paired_differences_and_sample_sd(self):
        ix={(r['scenario'],r['configuration'],r['seed']):float(r['balanced_accuracy']) for r in self.ba}
        rows=list(csv.DictReader((OUT/'seri_gap_ba.csv').read_text().splitlines()))
        for r,(a,b,c) in zip(rows,[('E1','E2','baseline'),('E1','E2','selected'),('E3','E4','baseline')]):
            v=[100*(ix[a,c,s]-ix[b,c,s]) for s in ('1103','2207','3301')]
            self.assertAlmostEqual(float(r['mean_pp']),statistics.mean(v),places=10)
            self.assertAlmostEqual(float(r['sd_pp']),statistics.stdev(v),places=10)
        self.assertEqual(len(rows),3)

    def test_training_uses_nine_unique_runs(self):
        groups={(r['source'],r['configuration'],r['seed']) for r in self.history}
        self.assertEqual(len(groups),9);self.assertEqual(len(self.history),135)
        self.assertNotIn(('iium','selected','1103'),groups)
        self.assertNotIn('train_ba',self.history[0])
        for run in self.receipt['history_runs']:
            rows=[r for r in self.history if all(r[k]==run[k] for k in ('source','configuration','seed'))]
            self.assertEqual(len(rows),run['epochs_completed'])
            self.assertEqual([int(r['epoch']) for r in rows if r['checkpoint_selected']=='True'][-1],run['best_epoch'])

    def test_sources_still_unchanged(self):
        self.assertEqual(hashlib.sha256((ROOT/'hasil_eksperimen_analisis.tar.gz').read_bytes()).hexdigest(),self.receipt['archive_sha256'])
        form=next((ROOT/'qualitative_result').glob('*.pdf'))
        self.assertEqual(hashlib.sha256(form.read_bytes()).hexdigest(),self.receipt['form_sha256'])

    def test_form_preservation_and_print_settings(self):
        self.assertEqual(self.receipt['instrument']['pages'],49)
        self.assertEqual(self.receipt['instrument']['unchanged_case_images'],32)
        self.assertEqual(self.receipt['instrument']['unchanged_questions'],48)
        self.assertEqual(self.receipt['png_dpi'],300)
        self.assertGreaterEqual(self.receipt['main_axis_font_pt'],14)


if __name__=='__main__':unittest.main()

"""Local Bab VI consistency checks; no inference, training, network or edits."""
import csv
import importlib.util
import json
from pathlib import Path
import re
import statistics
import unittest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('bab6_assets',ROOT/'scripts/build_bab6_assets.py')
assets=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(assets)
BASE=ROOT/'docs/project/assets/bab6'
CHAPTER=ROOT/'docs/skripsi/chapters/bab6_hasil_dan_pembahasan_draft.md'


@unittest.skipUnless(CHAPTER.exists() and (BASE/'PRIVATE_evidence.json').exists() and (BASE/'lampiran_bab6.md').exists(),
                     'Generate local Bab VI assets; private source exports are intentionally not in Git')
class Bab6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text=CHAPTER.read_text()
        cls.evidence=json.loads((BASE/'PRIVATE_evidence.json').read_text())

    def test_columns_and_one_reviewer_policy(self):
        self.assertEqual([assets.column(i) for i in (1,26,27,52)],['A','Z','AA','AZ'])
        with self.assertRaises(ValueError):assets.response_cases([{}, {}, {}])

    def test_main_tables_match_generated_values(self):
        tables=(BASE/'tables.md').read_text()
        for i in range(1,10):
            block=re.search(r'^## 6\.'+str(i)+r'\n\n(.*?)(?=\n## |\Z)',tables,re.S|re.M).group(1).strip()
            self.assertIn(block,self.text,f'Table 6.{i}')

    def test_numbering_and_internal_references(self):
        for kind,n in [('Tabel',10),('Gambar',6)]:
            captions=re.findall(r'^\*\*'+kind+r' 6\.(\d+) ',self.text,re.M)
            self.assertEqual(captions,[str(i) for i in range(1,n+1)])
            refs=re.findall(r'\*\*'+kind+r' 6\.(\d+)\*\*',self.text)
            self.assertTrue(set(refs)<=set(captions))

    def test_links_and_supporting_images_exist(self):
        for path in [CHAPTER,ROOT/'docs/project/RENCANA_BAB6_HASIL_DAN_PEMBAHASAN.md',ROOT/'docs/project/CATATAN_DRAF_BAB6.md',BASE/'lampiran_bab6.md']:
            for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',path.read_text()):
                self.assertTrue((path.parent/link).exists(),(path.name,link))

    def test_qualitative_count_and_composition(self):
        e=self.evidence;self.assertEqual(e['respondent_count'],1)
        self.assertEqual(e['completed_cases'],16)
        self.assertEqual(e['missing_case_answers'],0)
        self.assertEqual(e['relevance_counts'],{'Relevan':2,'Sebagian relevan':10,'Tidak relevan':4})
        rows=e['supplementary_cases']
        self.assertEqual({r['reviewer_id'] for r in rows},{'P01'})
        self.assertEqual(sum(r['peak_in_padding'] for r in rows),4)
        self.assertEqual(sum(r['correct'] for r in rows),8)
        for scenario in ('E1','E2','E3','E4'):
            self.assertEqual(sum(r['scenario']==scenario for r in rows),4)

    def test_main_case_mapping_matches_narrative(self):
        mapping=self.evidence['original_case_mapping']
        self.assertEqual(self.evidence['main_original_cases'],['C01','C02','C03','C04'])
        self.assertEqual([mapping[k] for k in ['fkg_ub_000040','fkg_ub_000255','iium_001179','iium_000021']],['C01','C02','C03','C04'])

    def test_no_respondent_identity_exported(self):
        source=next((ROOT/'qualitative_result').glob('*.xlsx'))
        rows=assets.worksheet_rows(source.read_bytes())
        for key in ('B','C'):
            identity=rows[1][key].strip()
            self.assertTrue(identity)
            for path in (CHAPTER,BASE/'PRIVATE_case_responses.csv',BASE/'lampiran_bab6.md'):
                self.assertNotIn(identity.lower(),path.read_text().lower())

    def test_source_answers_preserved(self):
        source=next((ROOT/'qualitative_result').glob('*.xlsx'))
        originals=assets.response_cases(assets.worksheet_rows(source.read_bytes()))
        with (BASE/'PRIVATE_case_responses.csv').open() as stream:
            exported=list(csv.DictReader(stream))
        for a,b in zip(originals,exported):
            for key in ('case_id','reviewer_id','area_verbatim','reason_verbatim','relevance'):
                self.assertEqual(a[key],b[key])

    def test_sources_unchanged(self):
        import hashlib
        for name,digest in self.evidence['source_hashes'].items():
            path=ROOT/name if name.endswith('.tar.gz') else ROOT/'qualitative_result'/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)

    def test_source_statistics_independently_recomputed(self):
        with (ROOT/'docs/project/assets/analisis_eksperimen_20261029/per_run.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        index={(r['scenario'],r['configuration'],r['seed']):r for r in rows}
        for scenario,expected in [('E1',(-3.70,4.90)),('E2',(-1.70,.79))]:
            delta=[100*(float(index[scenario,'selected',seed]['balanced_accuracy'])-float(index[scenario,'baseline',seed]['balanced_accuracy'])) for seed in assets.SEEDS]
            self.assertAlmostEqual(statistics.mean(delta),expected[0],places=2)
            self.assertAlmostEqual(statistics.stdev(delta),expected[1],places=2)

    def test_no_template_placeholders_or_body_paths(self):
        self.assertNotRegex(self.text,r'\b(?:TODO|TBD|PLACEHOLDER)\b')
        self.assertNotIn('/home/ubuntu',self.text)
        self.assertNotIn('hasil_eksperimen_analisis.tar.gz',self.text)
        self.assertIn('satu penilai dari FKG',self.text)
        self.assertIn('sebagian relevan',self.text.lower())
        self.assertGreater(len(self.text.split()),4500)


if __name__=='__main__':unittest.main()

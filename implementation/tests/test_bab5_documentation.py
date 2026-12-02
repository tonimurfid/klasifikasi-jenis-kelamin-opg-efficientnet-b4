"""Read-only manuscript checks; no model loading, network, or study mutations."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / 'docs/skripsi/chapters/bab5_implementasi_draft.md'


class Bab5DocumentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = CHAPTER.read_text()

    def test_listings_are_sequential_and_match_actual_source(self):
        snippets = re.findall(r'```python\n(.*?)```\s+\*\*Kode Sumber 5\.(\d+) [^\n]+\*\*',self.text,re.S)
        self.assertEqual([int(n) for _,n in snippets], list(range(1,26)))
        normalize=lambda s:'\n'.join(l.strip() for l in s.strip().splitlines())
        sources=[normalize(p.read_text()) for p in (ROOT/'implementation/src/opg').glob('*.py')]
        for snippet,number in snippets:
            with self.subTest(number=number):
                self.assertTrue(any(normalize(snippet) in source for source in sources))

    def test_explanation_line_ranges_fit_excerpt(self):
        sections=re.findall(r'```python\n(.*?)```\s+\*\*Kode Sumber 5\.(\d+) [^\n]+\*\*(.*?)(?=```|\Z)',self.text,re.S)
        for code,number,prose in sections:
            length=len(code.strip().splitlines())
            for first,last in re.findall(r'Baris (\d+)(?:–(\d+))?',prose):
                self.assertLessEqual(int(last or first),length,f'Listing {number}')

    def test_tables_have_unique_sequential_captions(self):
        captions=re.findall(r'^\*\*Tabel 5\.(\d+) [^\n]+\*\*$',self.text,re.M)
        self.assertEqual(list(map(int,captions)),list(range(1,7)))
        refs=re.findall(r'\*\*Tabel 5\.(\d+)\*\*',self.text)
        self.assertTrue(set(refs)<=set(captions))

    def test_complete_structure_and_no_server_paths_or_missing_placeholders(self):
        self.assertEqual(re.findall(r'^## 5\.(\d+) ',self.text,re.M),list(map(str,range(1,8))))
        for forbidden in ('/home/ubuntu','/mnt/nas','TODO','TBD','[PERLU','[MENUNGGU'):
            self.assertNotIn(forbidden,self.text)
        self.assertIn('bukan pengembangan arsitektur baru',self.text)
        self.assertIn('bukan *macro-F1*',self.text)
        self.assertIn('bukan pengukuran kinerja penelitian',self.text)

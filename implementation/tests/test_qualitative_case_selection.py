"""Case-selection tests use synthetic predictions; no heatmaps or training."""
from pathlib import Path
import importlib.util
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/'qualitative_gradcam_form/select_cases.py'
spec=importlib.util.spec_from_file_location('select_qualitative_cases',SCRIPT)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class QualitativeSelectionTests(unittest.TestCase):
    def fixture(self):
        predictions={};groups={}
        for sc in module.SCENARIOS:
            rows=[]
            for label in (0,1):
                for predicted in (0,1):
                    for i in range(3):
                        sid=f'{sc}_{label}_{predicted}_{i}';groups[sid]='G_'+sid
                        rows.append(dict(sample_id=sid,label=str(label),prediction=str(predicted)))
            predictions[sc]=rows
        return predictions,groups

    def test_complete_deterministic_unique_groups(self):
        predictions,groups=self.fixture()
        selected=module.select_from_predictions(predictions,groups)
        self.assertEqual(selected,module.select_from_predictions(predictions,groups))
        self.assertEqual(len(selected),16)
        self.assertEqual(len({groups[r['sample_id']] for _,r,_ in selected}),16)
        for (sc,label,correct),row,n in selected:
            self.assertEqual(int(row['label']),label)
            self.assertEqual(int(row['prediction'])==label,correct)
            self.assertEqual(n,3)

    def test_empty_stratum_is_not_replaced(self):
        predictions,groups=self.fixture()
        predictions['E1']=[r for r in predictions['E1'] if not (r['label']=='0' and r['prediction']=='1')]
        selected=module.select_from_predictions(predictions,groups)
        empty=[(k,n) for k,r,n in selected if r is None]
        self.assertEqual(empty,[(('E1',0,False),0)])

    def test_reuse_retains_required_strata_when_unique_group_impossible(self):
        predictions,groups=self.fixture()
        groups={sid:'same_recorded_group' for sid in groups}
        selected=module.select_from_predictions(predictions,groups)
        self.assertEqual(sum(r is not None for _,r,_ in selected),16)
        self.assertEqual(len({groups[r['sample_id']] for _,r,_ in selected}),1)

    def test_input_order_does_not_change_selection(self):
        predictions,groups=self.fixture()
        baseline=module.select_from_predictions(predictions,groups)
        reverse={sc:list(reversed(rows)) for sc,rows in predictions.items()}
        self.assertEqual(baseline,module.select_from_predictions(reverse,groups))

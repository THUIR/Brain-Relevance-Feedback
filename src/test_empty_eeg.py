"""Run from src with python -m unittest test_empty_eeg."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from eeg_validity import has_eeg, scored_feedback
from part0_generate_eeg_score import per_thread
from part1_brain_decoding_results import evaluate
from system.system_client import Eeg_classifier, Re_ranker


class EmptyEEGTests(unittest.TestCase):
    def test_missing(self):
        for x in (None, {}, [], {'fs': None}, {'fs': []}, {'fs': [[]]}, np.empty((64, 0))):
            self.assertFalse(has_eeg(x))
        self.assertTrue(has_eeg({'fs': [[[0.0]]]}))

    def run_subject(self, data):
        with tempfile.TemporaryDirectory() as root:
            old = os.getcwd()
            self.addCleanup(os.chdir, old)
            for name in ('src', 'release/idx2eeg', 'release/idx2eeg_score'):
                (Path(root) / name).mkdir(parents=True)
            os.chdir(Path(root) / 'src')
            Path('../release/idx2eeg/u.json').write_text(json.dumps(data))
            items = [dict(idx=i, motion='serp' if i < 4 else 'land',
                          raw_d=i, score=3 if i % 2 else 1) for i in range(6)]
            with patch('system.system_client.joblib.load') as load, patch(
                    'numpy.random.normal', side_effect=AssertionError('unexpected simulation')):
                load.return_value.predict_proba.side_effect = [[0.1], [0.8], [0.4]]
                metrics = per_thread('u', {'u': {'raw_q2raw_d2info': {'q': items}}}, True, '')
            scores = json.loads(Path('../release/idx2eeg_score/u.json').read_text())
            os.chdir(old)
            return metrics, scores

    def test_mixed(self):
        x = {'fs': [[[1.0], [2.0]]]}
        metrics, scores = self.run_subject({'0': x, '1': {}, '2': None, '3': x, '4': x, '5': {'fs': []}})
        self.assertEqual(scores, {'0': 0.1, '3': 0.8, '4': 0.4})
        self.assertEqual(metrics['skipped_empty'], {'serp': 2, 'land': 1})
        self.assertEqual(metrics['serp_info'], [[0, 1]] + [[0.1, 0.8]] * 3)
        self.assertEqual(metrics['serp_all'], 1.0)
        self.assertIsNone(metrics['land_all'])
        self.assertTrue(np.isnan(evaluate({'u': metrics})['land'][0]))

    def test_all_empty(self):
        metrics, scores = self.run_subject({})
        self.assertEqual(scores, {})
        self.assertIsNone(metrics['serp_all'])
        self.assertEqual(metrics['skipped_empty'], {'serp': 4, 'land': 2})
        self.assertTrue(np.isnan(evaluate({'u': metrics})['combined'][0]))

    def test_sparse_labels(self):
        with patch('system.system_client.joblib.load') as model:
            model.return_value.predict_proba.return_value = [0.7]
            clf = Eeg_classifier()
            clf.add_data('q', 9, {'fs': [[[1.0], [2.0]]]})
            clf.add_label('q', {9: 3})
            self.assertEqual(clf.y_true, [1])
            self.assertEqual(len(clf.x), len(clf.y_true))

    def test_online(self):
        ranker = Re_ranker.__new__(Re_ranker)
        ranker.mode = 'eeg'
        ranker.eeg_classifier = Mock()
        ranker.future_d_list, ranker.now_d_list = ['d'], []
        ranker.d2info, ranker.d2score = {}, {}
        ranker.update_status('q', 1, 'd', 0, {'fs': []})
        ranker.eeg_classifier.add_data.assert_not_called()
        self.assertEqual(ranker.now_d_list, [])
        self.assertEqual(ranker.future_d_list, [])
        ranker.eeg_classifier.add_data.return_value = (0.7, 0.6, 0.8)
        ranker.update_land('q', 1, 'd', [[1]])
        self.assertEqual(ranker.d2score['d'][3], 0.7)
        ranker.eeg_classifier.add_data.return_value = None
        ranker.update_land('q', 1, 'd', [[2]])
        self.assertEqual(ranker.d2score['d'][3], 0.7)

    def test_feedback(self):
        events = {'a': [dict(idx=1, motion='serp', d='a')],
                  'b': [dict(idx=2, motion='serp', d='b'), dict(idx=3, motion='land', d='b')]}
        for land, expected in ((False, ['a']), (True, ['b', 'a'])):
            docs, kept = scored_feedback(['b', 'a'], events, {'1': 0.0, '3': 0.8}, use_land=land)
            self.assertEqual(docs, expected)
            self.assertEqual(set(docs), set(kept))


if __name__ == '__main__':
    unittest.main()

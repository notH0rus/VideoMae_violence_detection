import json
import tempfile
import unittest
from pathlib import Path

from audit_rlvs import matching_frames, candidate_matches, conflicting_digests, portable_video_id
from analyze_external import grouped_intervals
from external_validation import verify_freeze
from experiment_utils import file_sha256


class ExternalTests(unittest.TestCase):
    def test_historical_candidates_do_not_depend_on_machine_path(self):
        self.assertEqual(portable_video_id('/old/computer/Violence/V_1.mp4'),
                         portable_video_id('/new/dataset/Violence/V_1.mp4'))
    def test_both_sides_of_conflicting_duplicate_are_flagged(self):
        rows=[{'path':'/RLVS/Violence/x.mp4','sha256':'same'},
              {'path':'/RLVS/NonViolence/y.mp4','sha256':'same'}]
        self.assertEqual(conflicting_digests(rows),{'same'})
    def test_perceptual_matches_require_same_reference_owner(self):
        query={'hashes':[0,2**64-1]}
        refs=[{'path':'a','hashes':[0,1]}, {'path':'b','hashes':[2**64-1,2**64-2]}]
        self.assertEqual(candidate_matches(query,refs,0),[])

    def test_perceptual_order_and_distinct_indices(self):
        self.assertIsNone(matching_frames([0,2**64-1],[2**64-1,0],0))
        self.assertIsNotNone(matching_frames([0,2**64-1],[0,2**64-1],0))
        self.assertIsNone(matching_frames([0],[0,0],0))

    def test_bootstrap_pairs_identical_models_and_groups(self):
        records={'a':{'label':0,'prediction':0,'probability':.1},
                 'b':{'label':1,'prediction':1,'probability':.9},
                 'c':{'label':0,'prediction':1,'probability':.8},
                 'd':{'label':1,'prediction':0,'probability':.2}}
        result=grouped_intervals(records,records,{'a':'x','b':'x','c':'y','d':'y'},100,42)
        self.assertEqual(result['n_units'],2)
        for metric in ['accuracy','f1','roc_auc']:
            self.assertEqual(result['intervals']['difference_T1_minus_T0'][metric]['ci95'],[0,0])
        with self.assertRaises(ValueError):grouped_intervals(records,records,{},100,42)

    def test_freeze_rejects_changed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);artifact=root/'code.py';artifact.write_text('original')
            freeze={'evaluation_role':'external_exploratory','artifacts_sha256':{str(artifact):file_sha256(artifact)}}
            path=root/'freeze.json';path.write_text(json.dumps(freeze));artifact.write_text('changed')
            with self.assertRaisesRegex(ValueError,'modificado después'):
                verify_freeze(path)

    def test_freeze_rejects_changed_video_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a.mp4';b=root/'b.mp4';a.write_bytes(b'a');b.write_bytes(b'b')
            manifest=root/'manifest.csv'
            manifest.write_text(f'path,label,split\n{a},non_violence,rlvs_test\n{b},violence,rlvs_test\n')
            freeze={'evaluation_role':'external_exploratory','artifacts_sha256':{},'manifest_path':str(manifest),
                    'n_samples':2,'video_sha256':{str(a):file_sha256(a),str(b):file_sha256(b)}}
            path=root/'freeze.json';path.write_text(json.dumps(freeze));a.write_bytes(b'new')
            with self.assertRaisesRegex(ValueError,'Video modificado'):
                verify_freeze(path)


if __name__=='__main__':unittest.main()

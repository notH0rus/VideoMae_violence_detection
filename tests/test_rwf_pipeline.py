import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiment_utils import inspect_manifest
from video_dataset import augment_clip_train, ViolenceVideoDataset
from train import run_train_epoch
from comparar_T0_T1 import build_table


class PipelineTests(unittest.TestCase):
    def test_augmentation_preserves_temporal_consistency(self):
        frame = np.random.default_rng(42).integers(0, 256, (64, 80, 3), dtype=np.uint8)
        frames = augment_clip_train([frame.copy() for _ in range(16)])
        self.assertEqual(len(frames), 16)
        self.assertTrue(all(np.array_equal(frames[0], frame) for frame in frames))

    def test_content_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = root/'a.avi', root/'b.avi'
            a.write_bytes(b'same video'); b.write_bytes(b'same video')
            manifest = root/'data.csv'
            with manifest.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['path', 'label', 'split'])
                writer.writerows([[a, 'violence', 'train'], [b, 'violence', 'val']])
            with self.assertRaisesRegex(ValueError, 'Contenido idéntico'):
                inspect_manifest(manifest, ['train', 'val'], check_content=True)

    def test_accumulation_matches_large_batches_including_remainder(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.head = nn.Linear(3, 2)
            def forward(self, pixel_values):
                return SimpleNamespace(logits=self.head(pixel_values))
        torch.manual_seed(42)
        micro = Model(); large = Model(); large.load_state_dict(micro.state_dict())
        x, y = torch.randn(7,3), torch.tensor([0,1,0,1,1,0,1])
        small_batches = [(x[i:i+2], y[i:i+2]) for i in range(0,7,2)]
        large_batches = [(x[:6],y[:6]), (x[6:],y[6:])]
        for model, batches, accumulation in [(micro,small_batches,3),(large,large_batches,1)]:
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
            run_train_epoch(model,batches,optimizer,scheduler,None,torch.device('cpu'),False,accumulation,1e6)
            self.assertEqual(scheduler.last_epoch, 2)
        for a,b in zip(micro.parameters(),large.parameters()):
            torch.testing.assert_close(a,b)

    def test_compare_rejects_different_data(self):
        def result(identity):
            return {'data_info':{'splits':{'val':{'samples_sha256':identity}}},
                    'split_used':'val','n_samples':400}
        with self.assertRaisesRegex(ValueError, 'mismas muestras'):
            build_table(result('rwf'), result('rlvs'))

    def test_dataset_does_not_hide_corrupt_video(self):
        dataset = ViolenceVideoDataset.__new__(ViolenceVideoDataset)
        dataset.samples = [{'path':'bad.avi','label':1}]
        dataset.strict = True
        dataset._log_error = lambda *args: None
        def fail(path):
            raise ValueError('corrupt')
        dataset._load_video_frames = fail
        with self.assertRaisesRegex(RuntimeError, 'No se pudo leer'):
            dataset[0]

class PreparationTests(unittest.TestCase):
    def test_preparation_keeps_training_copy_and_records_exclusion(self):
        from prepare_rwf import prepare
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = [root/f'{i}.avi' for i in range(3)]
            for video, content in zip(videos, [b'duplicate', b'duplicate', b'unique']):
                video.write_bytes(content)
            source, output = root/'original.csv', root/'clean.csv'
            with source.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['path','label','split'])
                writer.writerows([[videos[1],'violence','val'],
                                  [videos[0],'violence','train'],
                                  [videos[2],'non_violence','val']])
            prepare(source,output)
            with output.open() as stream:
                retained = list(csv.DictReader(stream))
            self.assertEqual({r['path'] for r in retained}, {str(videos[0]),str(videos[2])})
            self.assertTrue(source.exists())
            with self.assertRaises(FileExistsError):
                prepare(source,output)


if __name__ == '__main__':
    unittest.main()

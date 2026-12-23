import unittest
from unittest.mock import patch
from types import SimpleNamespace

from torch import nn
from analyze_convergence import summarize_history
from train import build_model


class ConvergenceTests(unittest.TestCase):
    def test_requires_two_consecutive_epochs_and_preserves_censoring(self):
        rows=[{'epoch':i+1,'val_loss':loss,'tiempo_epoca_seg':2,
               'completed_optimizer_steps':10*(i+1)} for i,loss in enumerate([.4,.2,.4,.2,.1])]
        result=summarize_history(rows,budget=5)
        self.assertEqual(result['attainment_epoch'],5)
        self.assertTrue(result['attained'])
        rows[-1]['val_loss']=.5
        result=summarize_history(rows,budget=5)
        self.assertFalse(result['attained'])
        self.assertIsNone(result['attainment_epoch'])
        self.assertEqual(result['restricted_epoch'],5)

    def test_rejects_missing_history(self):
        with self.assertRaises(ValueError):
            summarize_history([],budget=15)

    def test_classifier_only_freezes_norm_and_entire_encoder(self):
        model=nn.Module()
        model.videomae=nn.Module()
        model.videomae.embeddings=nn.Linear(2,2)
        model.videomae.encoder=nn.Module()
        model.videomae.encoder.layer=nn.ModuleList([nn.Linear(2,2) for _ in range(12)])
        model.fc_norm=nn.LayerNorm(2);model.classifier=nn.Linear(2,2)
        with patch('train.VideoMAEForVideoClassification.from_pretrained', return_value=model):
            result,info=build_model('unused',10,None,True,training_mode='classifier_only')
        trainable={name for name,param in result.named_parameters() if param.requires_grad}
        self.assertEqual(trainable,{'classifier.weight','classifier.bias'})
        self.assertEqual(info['frozen_layers'],12)


if __name__=='__main__':unittest.main()

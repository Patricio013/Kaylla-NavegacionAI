from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import json
import tempfile
import unittest

import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT

from partial_training.adapter import (CoveredBCE, PartialDetectionLoss, PartialDetectionValidator,
                                      filter_labels, mask_validation_scores)
from partial_training.policy import CLASSES, source_for, validate_training_args


class PartialTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_missing_classes_have_zero_negative_gradient_and_keep_positives(self):
        logits=torch.zeros((3,2,len(CLASSES)),requires_grad=True)
        targets=torch.zeros_like(logits)
        targets[0,1,2]=1
        criterion=CoveredBCE()
        criterion.filenames=['coco_1.jpg','mapillary_2.jpg','bdd100k_3.jpg']
        criterion(logits,targets).sum().backward()
        self.assertEqual(logits.grad[0,0,2].item(),0)
        self.assertLess(logits.grad[0,1,2].item(),0)
        self.assertGreater(logits.grad[1,0,2].item(),0)
        self.assertEqual(logits.grad[2,0,2].item(),0)
        self.assertEqual(logits.grad[1,0,7].item(),0)
        self.assertGreater(logits.grad[0,0,7].item(),0)

    def test_coco_stop_signs_do_not_create_general_sign_negatives(self):
        logits=torch.zeros((1,2,len(CLASSES)),requires_grad=True)
        targets=torch.zeros_like(logits)
        targets[0,1,5]=.8
        criterion=CoveredBCE()
        criterion.filenames=['coco_stop.jpg']
        criterion(logits,targets).sum().backward()
        self.assertEqual(logits.grad[0,0,5].item(),0)
        self.assertLess(logits.grad[0,1,5].item(),0)

    def test_covered_entries_keep_upstream_bce_values(self):
        logits=torch.randn((1,4,len(CLASSES)))
        targets=torch.zeros_like(logits)
        criterion=CoveredBCE()
        criterion.filenames=['bdd100k_example.jpg']
        actual=criterion(logits,targets)
        expected=F.binary_cross_entropy_with_logits(logits,targets,reduction='none')
        torch.testing.assert_close(actual[:,:,[0,1,4,5]],expected[:,:,[0,1,4,5]])

    def test_unknown_source_test_and_mixed_augmentations_are_rejected(self):
        for path in ['random.jpg','C:/dataset/images/test/coco_1.jpg']:
            with self.assertRaises(ValueError): source_for(path)
        for augmentation in ['mosaic','mixup','cutmix','copy_paste']:
            args=SimpleNamespace(**{augmentation:1})
            with self.assertRaises(ValueError): validate_training_args(args)

    def test_validation_filters_predictions_and_gt_without_changing_input(self):
        batch={'im_file':['coco_1.jpg','mapillary_2.jpg'],
               'cls':torch.tensor([[5.],[0.],[2.],[7.]]),'batch_idx':torch.tensor([0,0,1,1]),
               'bboxes':torch.ones((4,4))}
        filtered=filter_labels(batch)
        self.assertEqual(filtered['cls'].view(-1).tolist(),[0.,2.])
        self.assertEqual(len(batch['cls']),4)
        pred=torch.ones((2,4+len(CLASSES),2))
        masked=mask_validation_scores((pred,[]),batch['im_file'])
        self.assertEqual(masked[0,4+5].sum().item(),0)
        self.assertEqual(masked[1,4+7].sum().item(),0)
        self.assertEqual(pred[0,4+5].sum().item(),2)
        reloaded=mask_validation_scores([pred,[]],batch['im_file'])
        torch.testing.assert_close(masked,reloaded)

    def test_ignored_classes_cannot_fill_max_det_before_nms(self):
        tmp=Path(__file__).resolve().parents[1]/'tmp'
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            validator=PartialDetectionValidator(save_dir=Path(folder),args={'max_det':1,'conf':.1,'plots':False})
            validator.nc=len(CLASSES)
            validator.end2end=False
            validator.source_filenames=('coco_1.jpg',)
            raw=torch.zeros((1,4+len(CLASSES),2))
            raw[0,:4,0]=torch.tensor([20.,20.,10.,10.])
            raw[0,:4,1]=torch.tensor([80.,80.,10.,10.])
            raw[0,4+2,0]=.99
            raw[0,4+0,1]=.6
            result=validator.postprocess(raw)
            self.assertEqual(result[0]['cls'].tolist(),[0.])

    def test_real_yolov8_loss_forward_backward_with_mixed_sources(self):
        model=DetectionModel('yolov8n.yaml',nc=len(CLASSES),verbose=False)
        model.names=dict(enumerate(CLASSES))
        model.args=SimpleNamespace(**deepcopy(DEFAULT_CFG_DICT))
        model.criterion=PartialDetectionLoss(model)
        model.train()
        batch={'img':torch.rand(3,3,64,64),
               'im_file':['coco_1.jpg','mapillary_2.jpg','bdd100k_3.jpg'],
               'batch_idx':torch.tensor([0,1,2]),'cls':torch.tensor([[7.],[2.],[1.]]),
               'bboxes':torch.tensor([[.5,.5,.3,.3]]*3)}
        losses,_=model.loss(batch)
        self.assertTrue(torch.isfinite(losses).all())
        losses.sum().backward()
        self.assertIsNone(model.criterion.bce.filenames)
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_preparation_uses_train_val_only_and_keeps_prior_exclusions(self):
        from train_partial import prepare
        tmp=Path(__file__).resolve().parents[1]/'tmp'
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            root=Path(folder)/'candidate'
            root.mkdir()
            rows=[]
            for source,prefix in [('COCO','coco'),('Mapillary','mapillary'),('BDD100K','bdd100k')]:
                for split in ['train','val']:
                    name=f'{prefix}_1'
                    image=root/'images'/split/f'{name}.jpg'
                    label=root/'labels'/split/f'{name}.txt'
                    image.parent.mkdir(parents=True,exist_ok=True)
                    label.parent.mkdir(parents=True,exist_ok=True)
                    image.write_bytes(b'content fingerprint fixture')
                    label.write_text('0 .5 .5 .2 .2\n')
                    rows.append({'source':source,'split':split,'image_id':name,
                                 'output_image':f'images/{split}/{name}.jpg','boxes':[[0,.5,.5,.2,.2]]})
            rows.append(dict(rows[0],image_id='excluded',output_image='images/train/coco_excluded.jpg'))
            rows.append({'split':'test','output_image':'images/test/coco_reserved.jpg'})
            (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            (root/'preparation.json').write_text(json.dumps({'classes':CLASSES,
                'visual_review':{'excluded_training_images':['images/train/coco_excluded.jpg']}}),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()): report=prepare(root,Path(folder)/'prepared',False)
            self.assertFalse(report['test_used'])
            self.assertEqual(sum(report['counts'].values()),6)
            self.assertNotIn('test:',(Path(folder)/'prepared/data.yaml').read_text())
            self.assertFalse(any('excluded' in s or '/test/' in s for s in report['samples']))


if __name__=='__main__': unittest.main()

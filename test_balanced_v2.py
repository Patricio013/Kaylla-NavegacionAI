import unittest
import torch
from ultralytics import YOLO
from pathlib import Path
from partial_training.adapter import remap_coco_head, CoveredBCE, mask_validation_scores
from partial_training.policy import CLASSES_V2
from dataset_tools.build_balanced_v2 import clear_classes


class BalancedV2Tests(unittest.TestCase):
    def test_coco_features_and_named_rows_are_preserved(self):
        torch.set_num_threads(2)
        model=YOLO(str(Path(__file__).parent/'yolov8n.pt')).model
        branch=model.model[-1].cv3[0]
        original=branch[-1].weight.detach().clone()
        body=branch[0].conv.weight.detach().clone()
        model=remap_coco_head(model)
        self.assertEqual(model.model[-1].nc,13)
        self.assertTrue(torch.equal(body,model.model[-1].cv3[0][0].conv.weight))
        self.assertTrue(torch.equal(original[16],model.model[-1].cv3[0][-1].weight[11]))
        self.assertTrue(torch.equal(original[58],model.model[-1].cv3[0][-1].weight[12]))
        model.eval()
        with torch.no_grad(): output=model(torch.zeros(1,3,64,64))[0]
        self.assertEqual(output.shape[1],17)
        self.assertTrue(torch.isfinite(output).all())

    def test_unknown_source_negatives_do_not_penalize_dogs_or_plants(self):
        logits=torch.zeros(2,3,13,requires_grad=True)
        loss=CoveredBCE(CLASSES_V2)
        loss.filenames=['coco_1.jpg','mapillary_1.jpg']
        loss(logits,torch.zeros_like(logits)).sum().backward()
        self.assertTrue((logits.grad[0,:,11:]>0).all())
        self.assertTrue((logits.grad[1,:,11:]==0).all())

    def test_common_class_mask_applies_before_detection_cap(self):
        values=torch.ones(1,17,5)
        masked=mask_validation_scores(values,['coco_1.jpg'],CLASSES_V2,list(range(11)))
        self.assertTrue((masked[:,15:,:]==0).all())
        self.assertTrue((masked[:,4,:]==1).all())

    def test_selection_changes_images_not_annotation_boxes(self):
        row={'width':640,'height':480,'boxes':[[7,.5,.5,.1,.1],[11,.5,.5,.01,.01]]}
        self.assertEqual(clear_classes(row),{7})
        self.assertEqual(len(row['boxes']),2)


if __name__=='__main__': unittest.main()

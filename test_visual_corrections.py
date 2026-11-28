import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from dataset_tools.apply_visual_review import apply, validate_decisions


class VisualCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{'output_image':'images/train/a.jpg','source_sha256':'abc',
                    'split':'train','boxes':[[0,.5,.5,.2,.2]]}]
        self.decision={'image':'images/train/a.jpg','source_sha256':'abc',
                       'action':'reclassify','box_index':0,'expected_box':[0,.5,.5,.2,.2],
                       'new_class':1,'reason':'Visible vehicle, not person'}

    def test_valid_correction(self):
        validate_decisions(self.rows,[self.decision])

    def test_reserved_test_cannot_be_edited(self):
        self.rows[0]['split']='test'
        with self.assertRaises(ValueError): validate_decisions(self.rows,[self.decision])

    def test_changed_geometry_or_source_is_rejected(self):
        for key,value in [('source_sha256','other'),('expected_box',[0,.2,.5,.2,.2]),('new_class',99)]:
            bad=dict(self.decision,**{key:value})
            with self.assertRaises(ValueError): validate_decisions(self.rows,[bad])

    def test_added_box_requires_bounds_and_matching_export(self):
        self.rows[0]['export_size']=[640,360]
        addition=dict(self.decision,action='add_box',box=[2,.25,.5,.05,.5],
                      export_size=[640,360],export_sha256='image',labels_before_sha256='labels')
        validate_decisions(self.rows,[addition])
        for key,value in [('box',[2,0,.5,.1,.5]),('box',[2,.5,.5,0,.5]),
                          ('export_size',[1280,720]),('export_sha256',None)]:
            with self.assertRaises(ValueError): validate_decisions(self.rows,[dict(addition,**{key:value})])

    def test_apply_changes_only_reviewed_labels_and_filters_training_list(self):
        task_tmp=Path(__file__).resolve().parents[1]/'tmp'
        with tempfile.TemporaryDirectory(dir=task_tmp) as folder:
            root=Path(folder)
            (root/'review_v1').mkdir()
            rows=[]
            for split, name in [('train','a'),('train','b'),('test','c')]:
                row={'output_image':f'images/{split}/{name}.jpg','source_sha256':'abc',
                     'split':split,'boxes':[[0,.5,.5,.2,.2]]}
                rows.append(row)
                label=root/'labels'/split/f'{name}.txt'
                label.parent.mkdir(parents=True,exist_ok=True)
                label.write_text('0 .5 .5 .2 .2\n')
            (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            (root/'preparation.json').write_text('{}')
            (root/'data.candidate.yaml').write_text('train: images/train\n')
            decisions=[self.decision,{'image':'images/train/b.jpg','source_sha256':'abc',
                                     'action':'exclude_train','reason':'Objects depicted on a screen'}]
            path=root/'review_v1/decisions.json'
            path.write_text(json.dumps(decisions),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()): apply(root,path)
            self.assertTrue((root/'labels/train/a.txt').read_text().startswith('1 '))
            self.assertEqual((root/'labels/test/c.txt').read_text(),'0 .5 .5 .2 .2\n')
            listed=(root/'review_v1/train.filtered.txt').read_text().splitlines()
            self.assertEqual(len(listed),1)
            self.assertTrue(listed[0].endswith('/images/train/a.jpg'))
            self.assertTrue((root/'review_v1/visual_corrections/labels/train/a.txt').exists())

    def test_addition_preserves_previous_exclusions_and_allows_named_batches(self):
        from dataset_tools.audit_sources import sha256
        task_tmp=Path(__file__).resolve().parents[1]/'tmp'
        with tempfile.TemporaryDirectory(dir=task_tmp) as folder:
            root=Path(folder)
            (root/'review_v1').mkdir()
            row=dict(self.rows[0],export_size=[640,360])
            image=root/row['output_image']
            image.parent.mkdir(parents=True)
            image.write_bytes(b'exported image fingerprint fixture')
            label=root/'labels/train/a.txt'
            label.parent.mkdir(parents=True)
            label.write_text('0 .5 .5 .2 .2\n')
            (root/'manifest.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
            prep={'visual_review':{'excluded_training_images':['images/train/a.jpg'],'reclassified_boxes':3}}
            (root/'preparation.json').write_text(json.dumps(prep),encoding='utf-8')
            (root/'data.candidate.yaml').write_text('train: review_v1/train.filtered.txt\n')
            addition=dict(self.decision,action='add_box',box=[2,.25,.5,.05,.5],
                          export_size=[640,360],export_sha256=sha256(image),labels_before_sha256=sha256(label))
            decisions=root/'review_v1/add.json'
            decisions.write_text(json.dumps([addition]),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()): apply(root,decisions,'batch_001')
            updated=json.loads((root/'preparation.json').read_text(encoding='utf-8'))
            self.assertEqual(updated['visual_review']['reclassified_boxes'],3)
            self.assertEqual(updated['visual_review']['added_boxes'],1)
            self.assertEqual(len(label.read_text().splitlines()),2)
            self.assertEqual((root/'review_v1/train.filtered.txt').read_text(),'')
            self.assertTrue((root/'review_v1/batches/batch_001/labels/train/a.txt').exists())


if __name__=='__main__': unittest.main()

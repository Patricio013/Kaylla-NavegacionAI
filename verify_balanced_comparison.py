import json
from pathlib import Path
from dataset_tools.audit_sources import sha256
BASE=Path(__file__).resolve().parent
OLD=BASE/'datasets/navigation_candidate_v1'
NEW=BASE/'datasets/navigation_balanced_v2'


def main():
    original=(BASE/'datasets/partial_experiments/partial_full_v1/val.txt').read_text(encoding='utf-8').splitlines()
    target=[]
    for path in original:
        path=Path(path)
        new=NEW/'images/val'/path.name
        assert sha256(path)==sha256(new)
        before=[[float(v) for v in s.split()] for s in (OLD/'labels/val'/path.with_suffix('.txt').name).read_text().splitlines()]
        after=[[float(v) for v in s.split()] for s in (NEW/'labels/val'/path.with_suffix('.txt').name).read_text().splitlines()]
        assert before==[b for b in after if b[0]<11],path.name
        target.append(new.resolve().as_posix())
    assert len(set(target))==600
    (NEW/'common_val.txt').write_text('\n'.join(target)+'\n',encoding='utf-8')
    report={'verified_common_images':600,'original_class_labels_identical':True,
            'image_bytes_identical':True,'input_order_identical':True,
            'old_validation_list_sha256':sha256(BASE/'datasets/partial_experiments/partial_full_v1/val.txt'),
            'common_validation_list_sha256':sha256(NEW/'common_val.txt')}
    (NEW/'comparison_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__': main()

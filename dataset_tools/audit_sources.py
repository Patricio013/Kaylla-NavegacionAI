import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile
try:
    from .bdd_records import normalize_record
except ImportError:
    from bdd_records import normalize_record
from datetime import datetime, timezone

WORKSPACE = Path(__file__).resolve().parents[2]
CLASSES = ['person', 'vehicle', 'sidewalk', 'post', 'cone', 'pothole',
           'traffic-light', 'traffic-sign', 'barrier', 'chair', 'table', 'sofa', 'door', 'bed']
COCO_MAPPING = {
    'person': 'person', 'bicycle': 'vehicle', 'car': 'vehicle', 'motorcycle': 'vehicle',
    'bus': 'vehicle', 'train': 'vehicle', 'truck': 'vehicle', 'traffic light': 'traffic-light',
    'stop sign': 'traffic-sign', 'chair': 'chair', 'dining table': 'table', 'couch': 'sofa', 'bed': 'bed',
}
BDD_MAPPING = {'person': 'person', 'pedestrian': 'person', 'rider': 'person',
               'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'train': 'vehicle',
               'motor': 'vehicle', 'motorcycle': 'vehicle', 'bike': 'vehicle', 'bicycle': 'vehicle',
               'traffic light': 'traffic-light', 'traffic sign': 'traffic-sign'}


def map_mapillary(name):
    if name in {'human--person--individual', 'human--rider--bicyclist', 'human--rider--motorcyclist', 'human--rider--other-rider'}:
        return 'person'
    if name.startswith('object--vehicle--') and name not in {'object--vehicle--boat', 'object--vehicle--vehicle-group'}:
        return 'vehicle'
    if name == 'construction--flat--sidewalk': return 'sidewalk'
    if name in {'object--support--pole', 'object--support--utility-pole'}: return 'post'
    if name == 'object--traffic-cone': return 'cone'
    if name == 'object--pothole': return 'pothole'
    if name.startswith('object--traffic-light--'): return 'traffic-light'
    if name.startswith('object--traffic-sign--'): return 'traffic-sign'
    if name in {'construction--barrier--temporary', 'construction--barrier--fence',
                'construction--barrier--concrete-block', 'construction--barrier--guard-rail'}:
        return 'barrier'
    return None


def normalized_box(box, width, height):
    if len(box) != 4 or width <= 0 or height <= 0:
        return None
    x, y, w, h = box
    if not all(math.isfinite(v) for v in box) or w <= 0 or h <= 0:
        return None
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def names_in(path, suffix):
    return {entry.name for entry in os.scandir(path) if entry.name.lower().endswith(suffix)}


def audit_annotations(path, image_dir, panoptic=False):
    print(f'Leyendo {path}', flush=True)
    with path.open(encoding='utf-8') as file: data = json.load(file)
    images = {row['id']: row for row in data['images']}
    categories = {row['id']: row for row in data['categories']}
    actual_images = names_in(image_dir, ('.jpg', '.jpeg', '.png'))
    missing = sorted(row['file_name'] for row in images.values() if row['file_name'] not in actual_images)
    counts, things, stuff, invalid_categories = Counter(), Counter(), Counter(), Counter()
    invalid, clipped, crowd, unknown = 0, 0, 0, 0
    for ann in data['annotations']:
        image = images.get(ann['image_id'])
        if image is None:
            unknown += 1
            continue
        for segment in ann['segments_info'] if panoptic else [ann]:
            category = categories.get(segment['category_id'])
            if category is None:
                unknown += 1
                continue
            counts[category['name']] += 1
            (things if category.get('isthing', 1) else stuff)[category['name']] += 1
            box = segment.get('bbox', [])
            if normalized_box(box, image['width'], image['height']) is None:
                invalid += 1
                invalid_categories[category['name']] += 1
            elif box[0] < 0 or box[1] < 0 or box[0] + box[2] > image['width'] or box[1] + box[3] > image['height']:
                clipped += 1
            crowd += bool(segment.get('iscrowd', 0))
    result = {
        'annotation_file': str(path), 'sha256': sha256(path), 'image_directory': str(image_dir),
        'declared_images': len(images), 'image_files': len(actual_images),
        'missing_images': len(missing), 'missing_examples': missing[:5],
        'annotations_or_segments': sum(counts.values()), 'invalid_boxes': invalid,
        'boxes_requiring_clipping': clipped, 'crowd_annotations': crowd, 'unknown_references': unknown,
        'nonconvertible_boxes_by_category': dict(sorted(invalid_categories.items())),
        'geometry_note': 'Degenerate regions, including one-pixel mask extents, cannot be exported as positive-size YOLO boxes; this alone does not mean the original segmentation is corrupt.',
        'categories': [categories[k] for k in sorted(categories)],
        'counts_by_category': dict(sorted(counts.items())),
        'instance_counts': dict(sorted(things.items())), 'semantic_region_counts': dict(sorted(stuff.items())),
        'integrity_scope': 'File names and annotation geometry; no full image decoding or all-image duplicate audit.',
    }
    if panoptic:
        mask_names = names_in(path.parent, '.png')
        result['missing_panoptic_masks'] = sum(ann['file_name'] not in mask_names for ann in data['annotations'])
    return result


def prefetched_file_bytes(files, workers=8):
    def read(path):
        try:
            return path.read_bytes(), None
        except OSError as error:
            return b'', error
    iterator = iter(files)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(workers * 2):
            path = next(iterator, None)
            if path is None: break
            pending.append((path, pool.submit(read, path)))
        while pending:
            path, future = pending.popleft()
            following = next(iterator, None)
            if following is not None:
                pending.append((following, pool.submit(read, following)))
            yield path, future.result()


def audit_bdd_split(files, image_dir, layout):
    from PIL import Image
    known_images = names_in(image_dir, '.jpg')
    counts, attribute_counts = Counter(), {key: Counter() for key in ['weather', 'scene', 'timeofday']}
    seen, missing = set(), []
    invalid, clipped, non_boxes, duplicate_images, errors, annotated_images = 0, 0, 0, 0, [], 0
    record_count, dimension_mismatches, dimension_samples = 0, [], 0
    fingerprint = hashlib.sha256()
    for index, (path, (raw, read_error)) in enumerate(prefetched_file_bytes(files)):
        if index % 5000 == 0:
            print(f'BDD {image_dir.name}: {index}/{len(files)} archivos revisados', flush=True)
        try:
            if read_error: raise read_error
            fingerprint.update(path.name.encode('utf-8') + b'\0' + hashlib.sha256(raw).digest())
            data = json.loads(raw)
            records = data if layout == 'merged' else [data]
            if not isinstance(records, list):
                raise ValueError('Expected an array in merged BDD annotations.')
            for record in records:
                name, labels, attributes = normalize_record(record)
                record_count += 1
                if name in seen: duplicate_images += 1
                seen.add(name)
                if name not in known_images: missing.append(name)
                if name in known_images and (index % 5000 == 0 or index == len(files) - 1) and dimension_samples < 40:
                    with Image.open(image_dir / name) as image:
                        size = image.size
                    dimension_samples += 1
                    if size != (1280, 720): dimension_mismatches.append({'image': name, 'size': size})
                for key, values in attribute_counts.items():
                    values[str(attributes.get(key, 'unknown'))] += 1
                boxes_in_image = 0
                for label in labels:
                    if 'box2d' not in label:
                        non_boxes += 1
                        continue
                    boxes_in_image += 1
                    category = label.get('category')
                    if not isinstance(category, str):
                        raise ValueError('Object has no category.')
                    box = label['box2d']
                    xyxy = [float(box[k]) for k in ['x1', 'y1', 'x2', 'y2']]
                    counts[category] += 1
                    x1, y1, x2, y2 = xyxy
                    if normalized_box([x1, y1, x2-x1, y2-y1], 1280, 720) is None:
                        invalid += 1
                    elif x1 < 0 or y1 < 0 or x2 > 1280 or y2 > 720:
                        clipped += 1
                annotated_images += boxes_in_image > 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append({'file': str(path), 'error': str(error)})
    return {'annotation_directory': str(files[0].parent) if files else None,
        'annotation_files': len(files), 'layout': layout,
        'release': ('Labels per-image (frames/objects); exact release not inferred from archive name'
                    if layout == 'per-image' else 'Detection 2020 (filename convention)' if files[0].name.startswith('det_') else 'Detection 2018 (filename convention)'),
        'fingerprint_sha256': fingerprint.hexdigest(),
        'fingerprint_method': 'SHA256 of sorted basename + NUL + SHA256(file bytes), concatenated',
        'images': record_count, 'images_with_box_annotations': annotated_images,
        'missing_images': len(missing), 'missing_examples': missing[:5],
        'images_without_record': len(known_images - seen), 'duplicate_image_records': duplicate_images,
        'counts_by_category': dict(sorted(counts.items())), 'invalid_boxes': invalid,
        'boxes_requiring_clipping': clipped, 'non_box_objects': non_boxes,
        'invalid_files': len(errors), 'invalid_file_examples': errors[:8],
        'image_attributes': {key: dict(sorted(values.items())) for key, values in attribute_counts.items()},
        'sampled_image_dimensions': dimension_samples, 'dimension_mismatches': dimension_mismatches,
        'geometry_note': '1280x720 geometry, with deterministic header samples; not all images decoded.'}


def audit_bdd(root):
    base = root / 'BDD100K'
    result = {'image_counts': {}, 'splits': {}, 'ready': False,
              'test_policy': 'Only count test filenames; do not read test annotations or use them for training decisions.'}
    for split in ['train', 'val', 'test']:
        directory = base / 'bdd100k_images_100k' / '100k' / split
        result['image_counts'][split] = len(names_in(directory, '.jpg')) if directory.exists() else 0
    merged = {'train': [], 'val': []}
    per_image = {'train': [], 'val': []}
    for directory, dirs, filenames in os.walk(base):
        dirs[:] = [name for name in dirs if name.lower() not in {'test', 'images', 'info', 'bdd100k_images_100k'}]
        path = Path(directory)
        for split in ['train', 'val']:
            expected = {f'det_{split}.json', f'bdd100k_labels_images_{split}.json'}
            merged[split].extend(path / name for name in filenames if name in expected)
            if path.name == split and any('labels' in part.lower() or part.lower() == 'det_20' for part in path.parts):
                files = sorted(path / name for name in filenames if name.endswith('.json') and name not in expected)
                if files: per_image[split].append(files)
    for split in ['train', 'val']:
        candidates = [('merged', [path]) for path in sorted(merged[split])] + [('per-image', files) for files in per_image[split]]
        if not candidates:
            result.setdefault('issues', []).append(f'No {split} detection JSON found.')
            continue
        if len(candidates) != 1:
            result.setdefault('issues', []).append(f'Multiple {split} annotation layouts; select one explicitly.')
            continue
        layout, files = candidates[0]
        image_dir = base / 'bdd100k_images_100k' / '100k' / split
        result['splits'][split] = audit_bdd_split(files, image_dir, layout)
    result['ready'] = all(split in result['splits'] for split in ['train', 'val']) and not result.get('issues')
    if result['ready']:
        if len({s['release'] for s in result['splits'].values()}) != 1:
            result.setdefault('issues', []).append('Train and validation use different annotation releases.')
        for split, data in result['splits'].items():
            if data['missing_images'] or data['images_without_record'] or data['invalid_files'] or data['duplicate_image_records'] or data['dimension_mismatches']:
                result.setdefault('issues', []).append(f'{split}: incomplete correspondence, dimensions or malformed records; inspect split report.')
        result['ready'] = not result.get('issues')
    test_dir = base / 'bdd100k_labels' / '100k' / 'test'
    result['reserved_test_annotation_files'] = len(names_in(test_dir, '.json')) if test_dir.exists() else 0
    archive = base / 'bdd100k_det_20_labels.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as file:
            names = file.namelist()
            result['downloaded_det20_zip'] = {'file': str(archive), 'bytes': archive.stat().st_size,
                'jpeg_files': sum(n.lower().endswith('.jpg') for n in names),
                'json_files': sum(n.lower().endswith('.json') for n in names)}
    return result


def write_reports(root, output):
    if root.resolve() == output.resolve() or root.resolve() in output.resolve().parents:
        raise ValueError('Write reports outside the original source directory.')
    output.mkdir(parents=True, exist_ok=True)
    report = {'phase': 'source_audit', 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'training_started': False, 'sources': {}}
    coco = root / 'COCO'
    report['sources']['COCO'] = {split: audit_annotations(
        coco / 'annotations_trainval2017' / 'annotations' / f'instances_{split}2017.json',
        coco / f'{split}2017' / f'{split}2017') for split in ['train', 'val']}
    mapillary = root / 'Mapillary' / 'mapillarydataset'
    report['sources']['Mapillary'] = {split: audit_annotations(
        mapillary / directory / 'v2.0' / 'panoptic' / 'panoptic_2020.json',
        mapillary / directory / 'images', panoptic=True) for split, directory in [('train', 'training'), ('val', 'validation')]}
    report['sources']['Mapillary']['version'] = '2.0'
    report['sources']['Mapillary']['license_file'] = str(mapillary / 'LICENSE')
    report['sources']['Mapillary']['license_sha256'] = sha256(mapillary / 'LICENSE')
    report['sources']['Mapillary']['config_sha256'] = sha256(mapillary / 'config_v2.0.json')
    print('Revisando etiquetas BDD100K', flush=True)
    report['sources']['BDD100K'] = audit_bdd(root)
    rows = []
    for target in CLASSES:
        row = {'class': target}
        for split in ['train', 'val']:
            c = report['sources']['COCO'][split]
            m = report['sources']['Mapillary'][split]
            row[f'coco_{split}'] = sum(n for name, n in c['counts_by_category'].items() if COCO_MAPPING.get(name) == target)
            row[f'mapillary_instances_{split}'] = sum(n for name, n in m['instance_counts'].items() if map_mapillary(name) == target)
            row[f'mapillary_semantic_regions_{split}'] = sum(n for name, n in m['semantic_region_counts'].items() if map_mapillary(name) == target)
            b = report['sources']['BDD100K']['splits'].get(split, {})
            row[f'bdd_{split}'] = sum(n for name, n in b.get('counts_by_category', {}).items() if BDD_MAPPING.get(name) == target) if b else None
        row['note'] = ('Walkable context, not an obstacle instance.' if target == 'sidewalk' else
                       'Semantic regions; not guaranteed individual pothole boxes.' if target == 'pothole' else
                       'No mapped door annotation in these sources.' if target == 'door' else
                       'Use instance annotations for detector; review semantic barriers separately.' if target == 'barrier' else '')
        rows.append(row)
    report['class_coverage'] = rows
    report['ready_for_training'] = False
    report['remaining_steps'] = ['Confirm a single BDD annotation layout and review the correspondence audit.',
        'Confirm detection classes and separate sidewalk context/semantic regions.',
        'Prepare representative subsets, validate label coverage across sources, deduplicate and reserve a held-out split.',
        'Visually review converted labels and establish a CPU pilot before full training.']
    (output / 'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    with (output / 'class_coverage.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['# Auditoría de fuentes de navegación', '', 'No se modificaron los originales ni se inició entrenamiento.', '',
        '| Fuente | Entrenamiento | Validación | Estado |', '|---|---:|---:|---|']
    for name in ['COCO', 'Mapillary']:
        source = report['sources'][name]
        lines.append(f"| {name} | {source['train']['declared_images']} | {source['val']['declared_images']} | Anotaciones leídas; ver auditoría de geometría y archivos |")
    bdd = report['sources']['BDD100K']
    lines.append(f"| BDD100K | {bdd['image_counts'].get('train', 0)} imágenes | {bdd['image_counts'].get('val', 0)} imágenes | {'JSON de detección localizados y correspondencia comprobada' if bdd['ready'] else 'Revisar faltantes, formatos o correspondencia de etiquetas'} |")
    lines += ['', '## Decisiones pendientes', '',
        '- Una vereda es contexto de orientación, no un obstáculo que deba disparar la alerta.',
        '- Puerta no tiene etiquetas en el mapeo de estas fuentes. No prometer esa clase sin otros datos o anotación propia.',
        '- Bache es una categoría de regiones semánticas en Mapillary 2.0; no confundir sus regiones con instancias individuales.',
        '- Al unir fuentes, revisar objetos objetivo sin etiquetar en cada origen: podrían convertirse en falsos fondos durante el entrenamiento.',
        '- Las fuentes consultadas no aportan por sí solas la distancia métrica para ajustar el límite de tres metros.',
        '- El README de Mapillary Research indica restricciones de uso comercial; conservar su licencia junto al conjunto de investigación.',
        '', '## Geometría', '',
        'Se identifican cajas de área nula o no convertibles, incluidas regiones de máscara de un píxel. No se las debe exportar como cajas YOLO de tamaño cero ni interpretar automáticamente como corrupción del dataset original.',
        'Las celdas vacías de BDD100K en el CSV significan etiquetas todavía no disponibles, no ausencia comprobada de objetos.',
        '', '## Alcance de la comprobación', '',
        'Se cuentan nombres de archivos, categorías, referencias y geometría de anotaciones. No se afirma haber decodificado todas las imágenes, verificado cada máscara o eliminado duplicados visuales.',
        '', 'Detalles: `audit.json` y `class_coverage.csv`.']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Informe guardado en {output}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=WORKSPACE / 'visiondataset')
    parser.add_argument('--output', type=Path, default=WORKSPACE / 'NavegacionAI' / 'reports' / 'vision_sources_v1')
    args = parser.parse_args()
    write_reports(args.root.resolve(), args.output.resolve())

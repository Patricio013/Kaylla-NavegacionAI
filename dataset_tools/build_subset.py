import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

try:
    from .audit_sources import WORKSPACE, COCO_MAPPING, BDD_MAPPING, map_mapillary, normalized_box, prefetched_file_bytes, sha256
    from .bdd_records import normalize_record
except ImportError:
    from audit_sources import WORKSPACE, COCO_MAPPING, BDD_MAPPING, map_mapillary, normalized_box, prefetched_file_bytes, sha256
    from bdd_records import normalize_record

CLASSES = ['person', 'vehicle', 'post', 'cone', 'traffic-light', 'traffic-sign',
           'barrier', 'chair', 'table', 'sofa', 'bed']
SEED = 42


def rank(key):
    return hashlib.sha256(f'{SEED}:{key}'.encode()).hexdigest()


def split_for(source, original_split, name):
    if original_split == 'train':
        return 'train'
    group = Path(name).stem.split('-')[0] if source == 'BDD100K' else Path(name).stem
    return 'val' if int(rank(f'{source}:{group}')[:8], 16) % 2 == 0 else 'test'


def mapped_box(native_name, bbox, width, height, mapping):
    target = mapping(native_name) if callable(mapping) else mapping.get(native_name)
    if target not in CLASSES:
        return None
    geometry = normalized_box(bbox, width, height)
    if geometry is None:
        raise ValueError('Invalid target bounding box')
    return [CLASSES.index(target), *geometry]


def candidates_json(source, annotation, image_dir, original_split, stats):
    print(f'Leyendo {source} {original_split}', flush=True)
    data = json.loads(annotation.read_bytes())
    images = {row['id']: row for row in data['images']}
    categories = {row['id']: row for row in data['categories']}
    boxes, excluded = defaultdict(list), set()
    for ann in data['annotations']:
        image_id = ann['image_id']
        image = images[image_id]
        for obj in ann['segments_info'] if source == 'Mapillary' else [ann]:
            cat = categories[obj['category_id']]
            mapping = map_mapillary if source == 'Mapillary' else COCO_MAPPING
            target = mapping(cat['name']) if callable(mapping) else mapping.get(cat['name'])
            if target not in CLASSES or not cat.get('isthing', 1):
                continue
            if obj.get('iscrowd', 0):
                excluded.add(image_id)
                stats['target_crowd_boxes'] += 1
                continue
            try:
                box = mapped_box(cat['name'], obj['bbox'], image['width'], image['height'], mapping)
            except ValueError:
                excluded.add(image_id)
                stats['invalid_target_boxes'] += 1
                continue
            if box is not None:
                boxes[image_id].append(box)
    result = []
    for image_id, labels in boxes.items():
        if image_id in excluded:
            continue
        row = images[image_id]
        result.append({'source': source, 'original_split': original_split,
                       'split': split_for(source, original_split, row['file_name']),
                       'image_id': str(image_id), 'path': str(image_dir / row['file_name']),
                       'width': row['width'], 'height': row['height'], 'boxes': labels})
    stats['excluded_images_with_invalid_or_crowd_targets'] += len(excluded)
    return result


def candidates_bdd(root, original_split, stats):
    print(f'Leyendo BDD100K {original_split}', flush=True)
    files = sorted((root / 'bdd100k_labels/100k' / original_split).glob('*.json'))
    result = []
    for index, (path, (raw, error)) in enumerate(prefetched_file_bytes(files)):
        if error:
            raise error
        name, objects, attributes = normalize_record(json.loads(raw))
        boxes, invalid = [], False
        for obj in objects:
            if 'box2d' not in obj or BDD_MAPPING.get(obj.get('category')) not in CLASSES:
                continue
            b = obj['box2d']
            try:
                boxes.append(mapped_box(obj['category'], [b['x1'], b['y1'], b['x2'] - b['x1'], b['y2'] - b['y1']], 1280, 720, BDD_MAPPING))
            except ValueError:
                invalid = True
                stats['invalid_target_boxes'] += 1
        if invalid:
            stats['excluded_images_with_invalid_or_crowd_targets'] += 1
        elif boxes:
            result.append({'source': 'BDD100K', 'original_split': original_split,
                           'split': split_for('BDD100K', original_split, name),
                           'image_id': Path(name).stem,
                           'path': str(root / 'bdd100k_images_100k/100k' / original_split / name),
                           'width': 1280, 'height': 720, 'boxes': boxes, 'attributes': attributes})
        if index % 10000 == 0:
            print(f'BDD {original_split}: {index}/{len(files)}', flush=True)
    return result


def balanced_order(rows):
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        for class_id in {box[0] for box in row['boxes']}:
            buckets[class_id].append(index)
    for indices in buckets.values():
        indices.sort(key=lambda i: rank(rows[i]['source'] + ':' + rows[i]['image_id']), reverse=True)
    used, counts = set(), Counter()
    while buckets:
        class_id = min(buckets, key=lambda c: (counts[c], len(buckets[c]), c))
        indices = buckets[class_id]
        while indices and indices[-1] in used:
            indices.pop()
        if not indices:
            del buckets[class_id]
            continue
        index = indices.pop()
        used.add(index)
        row = rows[index]
        counts.update({box[0] for box in row['boxes']})
        yield row


def difference_hash(image):
    small = image.convert('L').resize((9, 8))
    pixels = list(small.get_flattened_data() if hasattr(small, 'get_flattened_data') else small.getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def build(output, train_count, eval_count):
    output.mkdir(parents=True, exist_ok=False)
    audit_path = WORKSPACE / 'NavegacionAI/reports/vision_sources_v1/audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    stats, pools = Counter(), defaultdict(list)
    root = WORKSPACE / 'visiondataset'
    for source in ['COCO', 'Mapillary', 'BDD100K']:
        for original_split in ['train', 'val']:
            if source == 'BDD100K':
                rows = candidates_bdd(root / source, original_split, stats)
            else:
                info = audit['sources'][source][original_split]
                annotation = Path(info['annotation_file'])
                if sha256(annotation) != info['sha256']:
                    raise ValueError(f'Annotations changed since audit: {annotation}')
                rows = candidates_json(source, annotation, Path(info['image_directory']), original_split, stats)
            for row in rows:
                pools[(source, row['split'])].append(row)
            del rows
            gc.collect()
    print('Exportando imágenes seleccionadas y etiquetas', flush=True)
    exact_seen, visual_seen, manifest, qa = set(), set(), [], {}
    bdd_groups = {}
    counts, instances = Counter(), defaultdict(Counter)
    with (output / 'manifest.jsonl').open('w', encoding='utf-8') as manifest_file:
        for split in ['test', 'val', 'train']:
            for source in ['COCO', 'Mapillary', 'BDD100K']:
                quota = train_count if split == 'train' else eval_count
                for row in balanced_order(pools[(source, split)]):
                    if counts[(source, split)] >= quota:
                        break
                    group = Path(row['path']).stem.split('-')[0]
                    if source == 'BDD100K' and group in bdd_groups and bdd_groups[group] != split:
                        stats['bdd_prefix_cross_split_rejected'] += 1
                        continue
                    path = Path(row['path'])
                    try:
                        content_hash = sha256(path)
                        with Image.open(path) as original:
                            original.load()
                            if original.size != (row['width'], row['height']):
                                stats['image_dimension_mismatch'] += 1
                                continue
                            image = original.convert('RGB')
                        visual_hash = difference_hash(image)
                        if content_hash in exact_seen or visual_hash in visual_seen:
                            stats['duplicates_or_identical_dhash_rejected'] += 1
                            continue
                    except (OSError, ValueError):
                        stats['unreadable_images'] += 1
                        continue
                    exact_seen.add(content_hash)
                    visual_seen.add(visual_hash)
                    if source == 'BDD100K':
                        bdd_groups[group] = split
                    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    stem = f'{source.lower()}_{row["image_id"]}'
                    image_dir, label_dir = output / 'images' / split, output / 'labels' / split
                    image_dir.mkdir(parents=True, exist_ok=True)
                    label_dir.mkdir(parents=True, exist_ok=True)
                    image.save(image_dir / f'{stem}.jpg', quality=92)
                    (label_dir / f'{stem}.txt').write_text(''.join(
                        f'{int(box[0])} ' + ' '.join(f'{v:.8f}' for v in box[1:]) + '\n' for box in row['boxes']), encoding='utf-8')
                    row.update({'output_image': f'images/{split}/{stem}.jpg', 'source_sha256': content_hash,
                                'dhash': f'{visual_hash:016x}', 'export_size': list(image.size)})
                    manifest_file.write(json.dumps(row, ensure_ascii=False) + '\n')
                    manifest.append(row)
                    counts[(source, split)] += 1
                    instances[split].update(CLASSES[int(box[0])] for box in row['boxes'])
                    for box in row['boxes']:
                        qa.setdefault((source, int(box[0])), row)
                    if counts[(source, split)] % 200 == 0:
                        print(f'{source} {split}: {counts[(source, split)]}/{quota}', flush=True)
    report = {'ready_for_training': False, 'training_started': False, 'seed': SEED,
              'classes': CLASSES, 'source_audit_sha256': sha256(audit_path),
              'requested_per_source': {'train': train_count, 'val': eval_count, 'test': eval_count},
              'images': {f'{source}/{split}': count for (source, split), count in counts.items()},
              'instances': dict(instances), 'filters': dict(stats), 'total_images': len(manifest),
              'deduplication': 'Exact file SHA256 and identical 64-bit difference hash, globally; evaluation first. Similar hashes and broader scene relationships not exhaustively reviewed.',
              'split_policy': 'Original train remains train; original val split by seeded SHA256. BDD first name prefix grouped conservatively. Official test files unopened.',
              'pending': ['Visual annotation review and missing target labels across sources',
                          'Review near duplicates and related scenes beyond identical dHash',
                          'Check domain and BDD weather/time representation; no indoor deployment validation yet',
                          'Review highly occluded and tiny objects, and add a verified sample of negative images'],
              'excluded_targets': {'door': 'No annotated examples in these sources',
                                   'sidewalk': 'Semantic orientation context, not instance obstacle',
                                   'pothole': 'Semantic regions require separate instance review'},
              'coverage': {'COCO': 'No pole/cone/temporary-barrier labels; traffic-sign covers stop signs only',
                           'Mapillary': 'Only mapped thing instances; indoor furniture absent; semantic barriers excluded',
                           'BDD100K': 'Person/rider, vehicles, lights and signs only; other target classes can be unlabelled'},
              'license_note': 'Mapillary Research has commercial restrictions; this research subset does not establish commercial permission.'}
    (output / 'preparation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    config = f'path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'
    config += ''.join(f'  {i}: {name}\n' for i, name in enumerate(CLASSES))
    (output / 'data.candidate.yaml').write_text(config, encoding='utf-8')
    qa_dir = output / 'revision'
    qa_dir.mkdir()
    for source in ['COCO', 'Mapillary', 'BDD100K']:
        samples = [(class_id, row) for (s, class_id), row in qa.items() if s == source]
        canvas = Image.new('RGB', (960, ((len(samples) + 2) // 3) * 260), 'white')
        for index, (class_id, row) in enumerate(sorted(samples)):
            with Image.open(output / row['output_image']) as original:
                tile = ImageOps.pad(original, (320, 230), color='white')
                overlay = original.copy()
                draw = ImageDraw.Draw(overlay)
                w, h = overlay.size
                for c, cx, cy, bw, bh in row['boxes']:
                    draw.rectangle(((cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h), outline='red' if c == class_id else 'cyan', width=2)
                tile = ImageOps.pad(overlay, (320, 230), color='white')
            x, y = (index % 3) * 320, (index // 3) * 260
            canvas.paste(tile, (x, y+25))
            ImageDraw.Draw(canvas).text((x+3, y+5), CLASSES[class_id], fill='black')
        canvas.save(qa_dir / f'{source}.jpg')
    lines = ['# Subconjunto candidato de navegación', '',
             f'Imágenes exportadas: **{len(manifest)}**. Semilla: {SEED}. Resolución máxima: 640 px.', '',
             '| Fuente | Entrenamiento | Validación | Prueba reservada |', '|---|---:|---:|---:|']
    for source in ['COCO', 'Mapillary', 'BDD100K']:
        lines.append(f'| {source} | {counts[(source,"train")]} | {counts[(source,"val")]} | {counts[(source,"test")]} |')
    lines += ['', '## Estado', '', '**Candidato para revisión; todavía no listo para entrenar.** No se modificaron originales ni pesos activos.',
              'La selección favorece clases menos representadas dentro de cada fuente; no garantiza igual cantidad de cajas por clase.',
              'Se conservan todas las cajas válidas de las clases elegidas por imagen, incluidas las pequeñas. Se excluyen imágenes con cajas objetivo inválidas o crowd.',
              'Puerta queda pendiente; vereda y bache no se convierten automáticamente de segmentación a detección.', '',
              '## Revisión necesaria', '',
              'Las fuentes tienen cobertura diferente: objetos sin etiqueta podrían aprenderse como fondo. Antes de entrenar el detector unificado, revisar y completar esas etiquetas.',
              'Las láminas de revision/ muestran cajas rojas de la clase indicada y cian de las demás; son una muestra, no una validación exhaustiva.',
              'La deduplicación elimina SHA256 iguales y dHash idénticos. No descarta todas las escenas parecidas. Los tests oficiales no se abrieron.',
              'El test local se reserva a partir de val oficial y no debe emplearse para ajustar parámetros.',
              'Mapillary Research tiene restricciones comerciales. Estas cajas no enseñan distancia en metros.', '',
              '## Trazabilidad', '', 'manifest.jsonl registra imagen original, etiquetas normalizadas, split, hashes y tamaño exportado.',
              'preparation.json registra filtros, cantidades y pendientes. data.candidate.yaml conserva la configuración propuesta, pendiente de revisión.']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({'total_images': len(manifest), 'output': str(output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WORKSPACE / 'NavegacionAI/datasets/navigation_candidate_v1')
    parser.add_argument('--train-per-source', type=int, default=1000)
    parser.add_argument('--eval-per-source', type=int, default=200)
    args = parser.parse_args()
    build(args.output.resolve(), args.train_per_source, args.eval_per_source)

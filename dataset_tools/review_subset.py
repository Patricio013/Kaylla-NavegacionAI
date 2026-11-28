import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    from .build_subset import CLASSES, rank
    from .audit_sources import sha256
except ImportError:
    from build_subset import CLASSES, rank
    from audit_sources import sha256

MISSING_COVERAGE = {
    'COCO': ['post', 'cone', 'barrier', 'traffic-sign (except stop signs)'],
    'Mapillary': ['chair', 'table', 'sofa', 'bed', 'semantic barriers'],
    'BDD100K': ['post', 'cone', 'barrier', 'chair', 'table', 'sofa', 'bed'],
}


def unique_boxes(boxes):
    seen, result = set(), []
    for box in boxes:
        if tuple(box) not in seen:
            result.append(box)
            seen.add(tuple(box))
    return result


def phash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    median = np.median(low[1:])
    return sum(int(v > median) << i for i, v in enumerate(low))


def find_similar(rows, thumbs, hashes, distance=6, max_rmse=.08):
    pairs = []
    for i, row in enumerate(rows):
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() > distance:
                continue
            rmse = float(np.sqrt(np.mean((thumbs[i]-thumbs[j])**2)))
            if rmse <= max_rmse:
                pairs.append({'a': row['output_image'], 'b': rows[j]['output_image'],
                              'split_a': row['split'], 'split_b': rows[j]['split'],
                              'phash_distance': (hashes[i] ^ hashes[j]).bit_count(),
                              'thumbnail_rmse': round(rmse, 6),
                              'cross_split': row['split'] != rows[j]['split'],
                              'confirmed_duplicate': False})
    return sorted(pairs, key=lambda p: (not p['cross_split'], p['thumbnail_rmse']))


def draw_sample(root, row, focus=None):
    with Image.open(root / row['output_image']) as image:
        image = image.convert('RGB')
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for c, cx, cy, bw, bh in row['boxes']:
        color = 'red' if focus is None or c == focus else 'cyan'
        coords = ((cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h)
        draw.rectangle(coords, outline=color, width=2)
        if focus is not None and c == focus and bw*w > 10:
            draw.text((max(0, coords[0]), max(0, coords[1])), str(int(c)), fill='red', stroke_width=1, stroke_fill='white')
    return ImageOps.pad(image, (480, 285), color='white')


def review(root):
    output = root / 'review_v1'
    output.mkdir(exist_ok=False)
    manifest_path = root / 'manifest.jsonl'
    before_sha = sha256(manifest_path)
    rows = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines()]
    backup, patches = output / 'backup', []
    backup.mkdir()
    for row in rows:
        corrected = unique_boxes(row['boxes'])
        if len(corrected) == len(row['boxes']) or row['split'] == 'test':
            continue
        label = root / 'labels' / row['split'] / (Path(row['output_image']).stem + '.txt')
        destination = backup / 'labels' / row['split'] / label.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(label, destination)
        patches.append({'image': row['output_image'], 'reason': 'Identical YOLO class and normalized geometry repeated',
                        'removed': len(row['boxes'])-len(corrected), 'original_label_sha256': sha256(label),
                        'original_boxes': row['boxes']})
        row['boxes'] = corrected
        label.write_text(''.join(f'{int(b[0])} '+ ' '.join(f'{v:.8f}' for v in b[1:])+'\n' for b in corrected), encoding='utf-8')
    if patches:
        shutil.copy2(manifest_path, backup / manifest_path.name)
        shutil.copy2(root / 'preparation.json', backup / 'preparation.json')
        manifest_path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')
        prep = json.loads((root / 'preparation.json').read_text(encoding='utf-8'))
        instances = defaultdict(Counter)
        for row in rows:
            instances[row['split']].update(CLASSES[int(box[0])] for box in row['boxes'])
        prep['instances'] = dict(instances)
        prep['review_corrections'] = {'exact_redundant_labels_removed': sum(p['removed'] for p in patches),
                                      'manifest_before_sha256': before_sha,
                                      'manifest_after_sha256': sha256(manifest_path),
                                      'test_labels_modified': False}
        (root / 'preparation.json').write_text(json.dumps(prep, indent=2, ensure_ascii=False), encoding='utf-8')
    (output / 'corrections.json').write_text(json.dumps(patches, indent=2), encoding='utf-8')
    issues, thumbs, hashes, samples = [], [], [], defaultdict(list)
    distribution = defaultdict(lambda: defaultdict(Counter))
    print(f'Revisando resolución y huellas visuales de {len(rows)} imágenes', flush=True)
    for index, row in enumerate(rows):
        with Image.open(root / row['output_image']) as image:
            gray = np.asarray(image.convert('L'))
        thumbs.append(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)/255)
        hashes.append(phash(gray))
        w, h = row['export_size']
        small = [b for b in row['boxes'] if b[3]*w < 3 or b[4]*h < 3]
        flags = ['partial_source_annotation_coverage']
        if small:
            flags.append('target_under_3_pixels')
        if len(row['boxes']) >= 60:
            flags.append('dense_scene')
        issues.append({'image': row['output_image'], 'source': row['source'], 'split': row['split'],
                       'flags': '|'.join(flags), 'tiny_boxes': len(small),
                       'boxes': len(row['boxes']), 'status': 'pending_visual_review',
                       'missing_coverage': ', '.join(MISSING_COVERAGE[row['source']])})
        if row['split'] != 'test':
            for c in {int(box[0]) for box in row['boxes']}:
                area = max(b[3]*b[4] for b in row['boxes'] if b[0] == c)
                samples[(row['source'], c)].append((area, row))
            for attr, value in row.get('attributes', {}).items():
                if isinstance(value, str):
                    distribution[row['split']][attr][value] += 1
        if index % 1000 == 0:
            print(f'Imágenes revisadas automáticamente: {index}/{len(rows)}', flush=True)
    with (output / 'review_queue.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(issues[0]))
        writer.writeheader()
        writer.writerows(issues)
    print('Buscando imágenes parecidas; no se descartan automáticamente', flush=True)
    pairs = find_similar(rows, thumbs, hashes)
    (output / 'similar_pairs.json').write_text(json.dumps(pairs, indent=2), encoding='utf-8')
    selected, pages = [], []
    for source in MISSING_COVERAGE:
        tiles = []
        for (s, c), candidates in sorted(samples.items()):
            if s != source:
                continue
            candidates.sort(key=lambda x: (x[0], rank(x[1]['image_id'])))
            for label, position in [('pequeno', 0), ('mediano', len(candidates)//2), ('grande', -1)]:
                row = candidates[position][1]
                tiles.append((c, label, row))
                selected.append({'source': source, 'class': CLASSES[c], 'stratum': label,
                                 'image': row['output_image'], 'split': row['split']})
        for page_index, start in enumerate(range(0, len(tiles), 9)):
            page_tiles = tiles[start:start+9]
            canvas = Image.new('RGB', (1440, 960), 'white')
            for index, (c, label, row) in enumerate(page_tiles):
                x, y = index%3*480, index//3*320
                canvas.paste(draw_sample(root, row, c), (x, y+35))
                ImageDraw.Draw(canvas).text((x+4, y+4), f'{CLASSES[c]} / {label} / {row["split"]}', fill='black')
                ImageDraw.Draw(canvas).text((x+4, y+19), Path(row['output_image']).stem[:52], fill='black')
            filename = f'{source}_{page_index+1}.jpg'
            canvas.save(output / filename, quality=94)
            pages.append(filename)
    lookup = {row['output_image']: row for row in rows}
    for page_index, start in enumerate(range(0, min(len(pairs), 24), 4)):
        canvas = Image.new('RGB', (960, 1280), 'white')
        for index, pair in enumerate(pairs[start:start+4]):
            for side, key in enumerate(['a', 'b']):
                row = lookup[pair[key]]
                canvas.paste(draw_sample(root, row), (side*480, index*320+30))
                ImageDraw.Draw(canvas).text((side*480+3, index*320+5), f'{row["split"]}: {Path(pair[key]).stem[:45]}', fill='black')
        canvas.save(output / f'similar_{page_index+1}.jpg', quality=94)
    summary = {'automatically_checked_images': len(rows), 'visually_reviewed_images': 0,
               'sample_occurrences': len(selected), 'sample_unique_images': len({s['image'] for s in selected}),
               'tiny_object_images': sum(i['tiny_boxes'] > 0 for i in issues),
               'tiny_boxes': sum(i['tiny_boxes'] for i in issues),
               'redundant_labels_removed': sum(p['removed'] for p in patches),
               'similar_candidate_pairs': len(pairs), 'similar_cross_split_pairs': sum(p['cross_split'] for p in pairs),
               'similarity_policy': 'pHash Hamming <=6, grayscale thumbnail RMSE <=0.08; candidates, not confirmed duplicates',
               'bdd_attributes_train_val': {s: {a: dict(c) for a, c in attrs.items()} for s, attrs in distribution.items()},
               'test_label_changes': 0, 'ready_for_training': False,
               'missing_coverage': MISSING_COVERAGE, 'review_sheets': pages,
               'samples': selected, 'manifest_sha256': sha256(manifest_path)}
    (output / 'review.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Revisión del subconjunto', '',
             f'Control automático: {len(rows)} imágenes. Etiquetas redundantes corregidas: {summary["redundant_labels_removed"]}.',
             f'Imágenes con objetos de menos de 3 px: {summary["tiny_object_images"]}. Se conservan sus etiquetas.',
             f'Pares visualmente parecidos: {len(pairs)}, de los cuales {summary["similar_cross_split_pairs"]} cruzan particiones. Pendientes de confirmar.', '',
             '**No se completaron cajas faltantes automáticamente ni se aprobó el dataset para entrenamiento.**',
             'Las hojas muestran una muestra de train/val por clase y tamaño; el estado visual se registra aparte después de examinarlas.',
             'review_queue.csv incluye las 4.200 imágenes y sus prioridades. El test no se usa para decidir clases, umbrales ni parámetros de entrenamiento.',
             'Las copias previas de las etiquetas corregidas y del manifiesto están en backup/. Los datasets originales permanecen intactos.', '',
             '## Pendientes', '',
             '- Ubicar y anotar objetos de clases que cada fuente omite; comprobar la imagen completa, no solo sus cajas actuales.',
             '- Confirmar o descartar los pares similares antes de garantizar separación de escenas.',
             '- Revisar objetos muy ocluidos y resolución para objetos diminutos.',
             '- Incorporar fondos negativos solo después de comprobar que no contienen objetivos sin anotar.',
             '- Las imágenes de vehículos no equivalen a capturas tomadas por un peatón; faltan validaciones representativas de Kaylla.']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['samples','bdd_attributes_train_val','missing_coverage']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    review(parser.parse_args().directory.resolve())

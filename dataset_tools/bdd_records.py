from pathlib import PurePosixPath


def normalize_record(record):
    if not isinstance(record, dict) or not isinstance(record.get('name'), str) or not record['name']:
        raise ValueError('Missing image name in BDD record.')
    name = record['name']
    if '/' in name or '\\' in name or name in {'.', '..'}:
        raise ValueError('BDD image names must not contain paths.')
    if not PurePosixPath(name).suffix:
        name += '.jpg'
    attributes = record.get('attributes') or {}
    if not isinstance(attributes, dict):
        raise ValueError('Invalid BDD image attributes.')
    if 'labels' in record:
        labels = record['labels'] or []
    elif 'frames' in record:
        frames = record['frames']
        if not isinstance(frames, list) or len(frames) != 1 or not isinstance(frames[0], dict) or 'objects' not in frames[0]:
            raise ValueError('Expected a single annotated frame for each detection image.')
        labels = frames[0]['objects'] or []
    else:
        raise ValueError('No detection labels or frame objects in BDD record.')
    if not isinstance(labels, list) or not all(isinstance(label, dict) for label in labels):
        raise ValueError('Invalid list of BDD detection objects.')
    return name, labels, attributes

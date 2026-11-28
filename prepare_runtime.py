import os
from pathlib import Path
from huggingface_hub import snapshot_download
import easyocr
from torch.hub import download_url_to_file


def main():
    cache = os.environ.get('MODEL_CACHE_DIR', str(Path(__file__).parent / 'model_cache'))
    for model_id in ('Salesforce/blip-image-captioning-base',
                     'Intel/zoedepth-nyu-kitti', 'Helsinki-NLP/opus-mt-en-es'):
        print(f'Descargando {model_id}', flush=True)
        snapshot_download(model_id, cache_dir=cache,
                          allow_patterns=['*.json', '*.safetensors', '*.bin', '*.spm', '*.txt'],
                          ignore_patterns=['tf_model*', 'flax_model*', 'onnx/*', 'openvino/*'])
    target = Path(os.environ.get('YOLO_MODEL_PATH', str(Path(__file__).parent / 'yolov8n.pt')))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix('.download')
        download_url_to_file('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt', str(temporary))
        temporary.replace(target)
    easyocr.Reader(['es', 'en'], gpu=False,
                   model_storage_directory=os.environ.get('EASYOCR_MODEL_DIR'))
    print('Modelos preparados.', flush=True)


if __name__ == '__main__':
    main()

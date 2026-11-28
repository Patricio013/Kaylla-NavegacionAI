from collections import OrderedDict
from threading import Lock
from pathlib import Path
import os

MODEL_ID = 'Helsinki-NLP/opus-mt-en-es'
MODEL_CACHE = os.environ.get('MODEL_CACHE_DIR', str(Path(__file__).resolve().parent / 'model_cache'))


class LocalTranslationModel:
    def __init__(self):
        from transformers import MarianMTModel, MarianTokenizer

        print(f'Cargando traductor local: {MODEL_ID}')
        self.tokenizer = MarianTokenizer.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE)
        self.model = MarianMTModel.from_pretrained(MODEL_ID, cache_dir=MODEL_CACHE)
        self.model.eval()

    def translate(self, caption):
        import torch

        inputs = self.tokenizer(caption, return_tensors='pt', truncation=True, max_length=256)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=128)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


class CaptionTranslator:
    def __init__(self, translator=None):
        self.translator = translator
        self.cache = OrderedDict()
        self.lock = Lock()

    def translate(self, caption):
        with self.lock:
            if caption in self.cache:
                self.cache.move_to_end(caption)
                return self.cache[caption]
            if self.translator is None:
                self.translator = LocalTranslationModel()
            result = self.translator.translate(caption)
            if not isinstance(result, str) or not result.strip():
                raise ValueError('No se recibió una traducción válida. Volvé a intentar.')
            self.cache[caption] = result
            if len(self.cache) > 256:
                self.cache.popitem(last=False)
            return result

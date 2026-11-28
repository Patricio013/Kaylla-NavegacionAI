# API de detección de obstáculos, lectura y transcripción
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import os
import io
from pypdf import PdfReader
import docx
import easyocr
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image as PILImage
from caption_translation import CaptionTranslator
import speech_recognition as sr
from pydub import AudioSegment
from obstacle_distance import MetricDepthEstimator, select_near_obstacles

depth_estimator = MetricDepthEstimator()

app = Flask(__name__)
CORS(app)

USE_PRETRAINED_COCO = True

CLASS_NAMES_ES = [
    'persona',
    'vehiculo',
    'vereda',
    'poste',
    'cono',
    'bache',
    'semaforo',
    'senal de transito',
    'valla',
    'silla',
    'mesa',
    'sillon',
    'puerta',
    'cama'
]

COCO_TO_KAYLLA_MAP = {
    0: 'persona',
    1: 'bici',
    2: 'vehiculo',
    3: 'vehiculo',
    5: 'vehiculo',
    7: 'vehiculo',
    9: 'semaforo',
    11: 'senal de transito',
    13: 'sillon',
    56: 'silla',
    57: 'sillon',
    59: 'cama',
    60: 'mesa'
}

if USE_PRETRAINED_COCO:
    print("=== Cargando detector YOLOv8n (COCO) ===")
    model = YOLO(os.environ.get('YOLO_MODEL_PATH', os.path.join(os.path.dirname(__file__), "yolov8n.pt")))
else:
    model_path = os.path.join(os.path.dirname(__file__), "runs", "detect", "yolov8_navigation-2", "weights", "best.pt")
    print(f"=== Cargando tu modelo de Tesis personalizado desde: {model_path} ===")
    model = YOLO(model_path)

print("=== Cargando modelo OCR (EasyOCR) en Español/Inglés ===")
ocr_reader = easyocr.Reader(['es', 'en'], gpu=False,
                            model_storage_directory=os.environ.get('EASYOCR_MODEL_DIR'))

print("=== Cargando modelo de descripción de imagen BLIP (Hugging Face) ===")
blip_cache = os.environ.get('MODEL_CACHE_DIR')
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", cache_dir=blip_cache)
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", cache_dir=blip_cache)
translator = CaptionTranslator()

@app.get('/health')
def health():
    return jsonify({'status': 'ready'})

@app.route("/detect", methods=["POST"])
def detect_obstacles():
    try:
        image_data = None
        if 'image' in request.files:
            image_data = request.files['image'].read()
        elif request.data:
            image_data = request.data

        if not image_data:
            return jsonify({"error": "No image data received"}), 400

        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Failed to decode image"}), 400

        scale = min(1.0, 960 / max(img.shape[:2]))
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        try:
            max_distance = float(request.form.get('max_distance_meters', 3))
            if not np.isfinite(max_distance) or not 1 <= max_distance <= 3:
                raise ValueError()
        except (TypeError, ValueError):
            return jsonify({"error": "La distancia debe estar entre 1 y 3 metros."}), 400

        results = model(img, conf=0.45, verbose=False)
        candidates = []
        for result in results:
            for box in result.boxes:
                cls_idx = int(box.cls[0].item())
                name = (COCO_TO_KAYLLA_MAP.get(cls_idx) if USE_PRETRAINED_COCO else
                        CLASS_NAMES_ES[cls_idx] if 0 <= cls_idx < len(CLASS_NAMES_ES) else None)
                if name:
                    candidates.append({"name": name, "confidence": float(box.conf[0].item()),
                                       "box": box.xyxyn[0].tolist()})

        near = []
        if candidates:
            try:
                depth = depth_estimator.predict(img)
            except Exception:
                app.logger.exception('No se pudo estimar la profundidad')
                return jsonify({"error": "Estimación de distancia no disponible.",
                                "closest_obstacle": None}), 503
            near = select_near_obstacles(candidates, depth, max_distance)
        closest = near[0] if near else None
        return jsonify({
            "status": "success",
            "closest_obstacle": closest['name'] if closest else None,
            "distance_meters": closest['distance_meters'] if closest else None,
            "max_distance_meters": max_distance,
            "distance_method": "monocular_metric_estimate",
            "obstacles": near,
        })

    except Exception as e:
        print(f"Error en inferencia: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/analyze", methods=["POST"])
def analyze_file():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']
        filename = file.filename.lower()
        file_bytes = file.read()

        if filename.endswith('.pdf'):
            print("Analizando documento PDF...")
            pdf_file = io.BytesIO(file_bytes)
            reader = PdfReader(pdf_file)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            text = text.strip()

            if not text:
                text = "El archivo PDF no contiene texto digital legible."

            return jsonify({
                "status": "success",
                "type": "document",
                "text": text
            })

        elif filename.endswith('.docx'):
            print("Analizando documento Word...")
            docx_file = io.BytesIO(file_bytes)
            doc = docx.Document(docx_file)
            text = "\n".join([p.text for p in doc.paragraphs]).strip()

            if not text:
                text = "El documento de Word está vacío o no contiene texto legible."

            return jsonify({
                "status": "success",
                "type": "document",
                "text": text
            })

        elif filename.endswith('.txt'):
            print("Analizando documento de Texto...")
            text = file_bytes.decode('utf-8', errors='ignore').strip()

            if not text:
                text = "El archivo de texto está vacío."

            return jsonify({
                "status": "success",
                "type": "document",
                "text": text
            })

        elif filename.endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
            print("Analizando imagen...")
            nparr = np.frombuffer(file_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                return jsonify({"error": "Failed to decode image"}), 400

            print("Ejecutando OCR...")
            ocr_results = ocr_reader.readtext(img)
            detected_words = [res[1] for res in ocr_results]
            ocr_text = " ".join(detected_words).strip()

            if len(ocr_text) > 15:
                print(f"Texto detectado por OCR: {ocr_text[:80]}...")
                return jsonify({
                    "status": "success",
                    "type": "ocr",
                    "text": ocr_text
                })

            else:
                print("No se detectó suficiente texto. Ejecutando descripción del entorno...")
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = PILImage.fromarray(img_rgb)

                inputs = blip_processor(pil_img, return_tensors="pt")
                out = blip_model.generate(**inputs)
                raw_caption = blip_processor.decode(out[0], skip_special_tokens=True)
                print(f"Descripción cruda: '{raw_caption}'")

                translated_caption = translator.translate(raw_caption)
                translated_caption = translated_caption.capitalize()
                print(f"Descripción traducida: '{translated_caption}'")

                return jsonify({
                    "status": "success",
                    "type": "caption",
                    "text": translated_caption
                })

        else:
            return jsonify({"error": "Formato de archivo no soportado. Sube PDF, DOCX, TXT o imágenes."}), 400

    except Exception as e:
        print(f"Error procesando archivo: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    try:
        file_key = 'audio' if 'audio' in request.files else 'file'
        if file_key not in request.files:
            return jsonify({"error": "No audio file uploaded"}), 400

        file = request.files[file_key]
        filename = file.filename.lower()
        file_bytes = file.read()

        print(f"Recibido archivo de audio: {filename} ({len(file_bytes)} bytes)")

        fmt = "m4a"
        if filename.endswith(".caf"):
            fmt = "caf"
        elif filename.endswith(".wav"):
            fmt = "wav"
        elif filename.endswith(".3gp") or filename.endswith(".3gpp"):
            fmt = "3gp"
        elif filename.endswith(".amr"):
            fmt = "amr"

        print(f"Decodificando audio en formato: {fmt}...")

        import tempfile
        import subprocess

        with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as temp_in:
            temp_in.write(file_bytes)
            temp_in_path = temp_in.name

        temp_out_path = temp_in_path + ".wav"

        try:
            ffmpeg_path = os.environ.get('FFMPEG_PATH', r"C:\ffmpeg\ffmpeg.exe" if os.name == 'nt' else 'ffmpeg')
            cmd = [ffmpeg_path, "-y", "-i", temp_in_path, temp_out_path]
            print(f"Convertidor: Ejecutando comando: {' '.join(cmd)}")
            
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

            with open(temp_out_path, "rb") as f:
                wav_bytes = f.read()
            wav_io = io.BytesIO(wav_bytes)

            recognizer = sr.Recognizer()
            with sr.AudioFile(wav_io) as source:
                audio_data = recognizer.record(source)
        finally:
            if os.path.exists(temp_in_path):
                os.remove(temp_in_path)
            if os.path.exists(temp_out_path):
                os.remove(temp_out_path)

        print("Enviando audio a transcriptor de Google...")
        text = recognizer.recognize_google(audio_data, language="es-AR")
        print("Transcripción de voz completada correctamente.")

        return jsonify({
            "status": "success",
            "text": text
        })

    except sr.UnknownValueError:
        print("Google STT: No se pudo entender el audio")
        return jsonify({"error": "No se pudo entender la voz hablada. Intenta hablar más lento y claro."}), 400
    except sr.RequestError as e:
        print(f"Google STT: Error de red/conexión: {e}")
        return jsonify({"error": "Error de conexión con el servicio de transcripción de voz."}), 502
    except Exception as e:
        print(f"Error procesando audio en el servidor: {str(e)}")
        return jsonify({"error": f"Error procesando el audio: {str(e)}"}), 500

if __name__ == "__main__":
    print("Iniciando API YOLOv8 en puerto 5000...")
    app.run(host="0.0.0.0", port=5000, debug=False)

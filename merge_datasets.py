import os
import sys
import shutil
import yaml
import random
import time

UNIFIED_CLASSES = [
    'person',
    'vehicle',
    'sidewalk',
    'post',
    'cone',
    'pothole',
    'traffic-light',
    'traffic-sign',
    'barrier',
    'chair',
    'table',
    'sofa',
    'door',
    'bed'
]

CLASS_MAPPING = {
    'person': 'person', 'pedestrian': 'person', 'rider': 'person', 'walker': 'person', 'people': 'person', 'persons': 'person',
    'car': 'vehicle', 'bus': 'vehicle', 'truck': 'vehicle', 'motorcycle': 'vehicle', 
    'bicycle': 'vehicle', 'bike': 'vehicle', 'vehicle': 'vehicle', 'van': 'vehicle', 'cars': 'vehicle', 'vehicles': 'vehicle',
    'sidewalk': 'sidewalk', 'vereda': 'sidewalk', 'sidewalks': 'sidewalk',
    'pole': 'post', 'post': 'post', 'utility-pole': 'post', 'postes': 'post', 'poles': 'post',
    'cone': 'cone', 'traffic cone': 'cone', 'cones': 'cone',
    'pothole': 'pothole', 'bache': 'pothole', 'crack': 'pothole', 'potholes': 'pothole',
    'traffic light': 'traffic-light', 'traffic_light': 'traffic-light', 'semaforo': 'traffic-light', 'traffic-lights': 'traffic-light',
    'traffic sign': 'traffic-sign', 'traffic_sign': 'traffic-sign', 'sign': 'traffic-sign', 'senal-transito': 'traffic-sign', 'signs': 'traffic-sign',
    'barrier': 'barrier', 'fence': 'barrier', 'barriers': 'barrier',
    'chair': 'chair', 'silla': 'chair', 'chairs': 'chair',
    'table': 'table', 'mesa': 'table', 'desk': 'table', 'dining-table': 'table', 'dining table': 'table', 'tables': 'table',
    'sofa': 'sofa', 'couch': 'sofa', 'sillon': 'sofa', 'sillón': 'sofa', 'sofas': 'sofa',
    'door': 'door', 'puerta': 'door', 'doors': 'door',
    'bed': 'bed', 'cama': 'bed', 'beds': 'bed'
}

DATASETS_CONFIG = [
    {
        "id": "ds_coco",
        "name": "COCO-Home",
        "workspace": "objectdetection-uzld5",
        "project": "coco-home-objects",
        "version": 8
    },
    {
        "id": "ds_street",
        "name": "Street-Objects",
        "workspace": "trt-p3dmy",
        "project": "street-objects",
        "version": 3
    },
    {
        "id": "ds_mapillary",
        "name": "Mapillary",
        "workspace": "class-bz1ka",
        "project": "mapillary-50bjc",
        "version": 8
    },
    {
        "id": "ds_bdd",
        "name": "BDD100k",
        "workspace": "pedro-azevedo-3c9ol",
        "project": "bdd100k-3zgda",
        "version": 5
    }
]

def safe_rmtree(path, retries=5, delay=0.8):
    if not os.path.exists(path):
        return
    for i in range(retries):
        try:
            shutil.rmtree(path)
            return
        except PermissionError:
            if i < retries - 1:
                time.sleep(delay)
            else:
                print(f"  [Aviso]: No se pudo borrar automáticamente {path} por bloqueo de Windows. Puedes borrarla manualmente luego.")

def merge_datasets():
    print("=== FUSIONADOR DE DATASETS DE NAVEGACIÓN PARA TESIS ===")
    
    api_key = input("Introduce tu Roboflow API Key: ").strip()
    if not api_key:
        print("Error: Necesitas tu API Key de Roboflow para descargar.")
        sys.exit(1)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Error: La librería 'roboflow' no está instalada.")
        return

    rf = Roboflow(api_key=api_key)
    base_dir = os.path.dirname(__file__)
    target_dataset_dir = os.path.join(base_dir, "dataset")

    if os.path.exists(target_dataset_dir):
        print("Limpiando carpeta de dataset unificado anterior...")
        safe_rmtree(target_dataset_dir)

    for split in ['train', 'val']:
        os.makedirs(os.path.join(target_dataset_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(target_dataset_dir, split, 'labels'), exist_ok=True)

    temp_dirs = []

    for config in DATASETS_CONFIG:
        print(f"\nDescargando {config['name']} desde Roboflow...")
        expected_path = os.path.join(base_dir, f"{config['project']}-{config['version']}")
        
        try:
            project = rf.workspace(config["workspace"]).project(config["project"])
            downloaded = project.version(config["version"]).download("yolov8")
            temp_dirs.append((config["id"], downloaded.location))
        except Exception as e:
            if os.path.exists(expected_path):
                print(f"  [Info]: La descarga de {config['name']} se extrajo correctamente (se omitió bloqueo de ZIP).")
                temp_dirs.append((config["id"], expected_path))
            else:
                print(f"Error al descargar {config['name']}: {e}")
                print("Continuando con los otros datasets...")

    print("\n=== Procesando y Unificando las Clases del Dataset ===")
    
    for ds_id, temp_path in temp_dirs:
        print(f"\nProcesando {ds_id} desde {temp_path}...")
        
        yaml_file = os.path.join(temp_path, "data.yaml")
        if not os.path.exists(yaml_file):
            print(f"  Advertencia: No se encontró data.yaml en {temp_path}. Saltando...")
            continue
            
        with open(yaml_file, 'r', encoding='utf-8') as f:
            ds_yaml = yaml.safe_load(f)
            
        original_classes = ds_yaml.get('names', [])
        if isinstance(original_classes, dict):
            original_classes_list = [original_classes[k] for k in sorted(original_classes.keys())]
        else:
            original_classes_list = original_classes

        print(f"  Clases originales en data.yaml: {original_classes_list}")

        local_to_unified_map = {}
        for local_idx, class_name in enumerate(original_classes_list):
            class_name_lower = class_name.lower().strip()
            mapped_class = CLASS_MAPPING.get(class_name_lower)
            if mapped_class and mapped_class in UNIFIED_CLASSES:
                unified_idx = UNIFIED_CLASSES.index(mapped_class)
                local_to_unified_map[local_idx] = unified_idx
                print(f"    [Mapeo]: '{class_name}' -> '{mapped_class}' (Nuevo ID: {unified_idx})")

        for split in ['train', 'val']:
            img_src_dir = os.path.join(temp_path, split, 'images')
            lbl_src_dir = os.path.join(temp_path, split, 'labels')
            
            if not os.path.exists(lbl_src_dir) or not os.path.exists(img_src_dir):
                img_src_dir = os.path.join(temp_path, 'images')
                lbl_src_dir = os.path.join(temp_path, 'labels')
                if not os.path.exists(lbl_src_dir):
                    continue

            if not os.path.exists(lbl_src_dir):
                continue
                
            label_files = [f for f in os.listdir(lbl_src_dir) if f.endswith('.txt')]
            
            for lbl_file in label_files:
                base_name = os.path.splitext(lbl_file)[0]
                image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
                img_file = None
                for ext in image_extensions:
                    potential_img = base_name + ext
                    if os.path.exists(os.path.join(img_src_dir, potential_img)):
                        img_file = potential_img
                        break
                        
                if not img_file:
                    continue
                
                unified_labels = []
                lbl_path = os.path.join(lbl_src_dir, lbl_file)
                
                try:
                    with open(lbl_path, 'r', encoding='utf-8', errors='ignore') as f:
                        lines = f.readlines()
                except Exception:
                    continue
                    
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        local_class_id = int(parts[0])
                        if local_class_id in local_to_unified_map:
                            new_class_id = local_to_unified_map[local_class_id]
                            new_line = f"{new_class_id} " + " ".join(parts[1:5])
                            unified_labels.append(new_line)

                if unified_labels:
                    new_filename = f"{ds_id}_{base_name}"
                    target_lbl_path = os.path.join(target_dataset_dir, split, 'labels', f"{new_filename}.txt")
                    with open(target_lbl_path, 'w', encoding='utf-8') as f:
                        f.write("\n".join(unified_labels) + "\n")
                        
                    target_img_path = os.path.join(target_dataset_dir, split, 'images', f"{new_filename}{os.path.splitext(img_file)[1]}")
                    shutil.copy(os.path.join(img_src_dir, img_file), target_img_path)

    val_img_dir = os.path.join(target_dataset_dir, 'val', 'images')
    val_lbl_dir = os.path.join(target_dataset_dir, 'val', 'labels')
    train_img_dir = os.path.join(target_dataset_dir, 'train', 'images')
    train_lbl_dir = os.path.join(target_dataset_dir, 'train', 'labels')

    if os.path.exists(val_img_dir) and len(os.listdir(val_img_dir)) == 0:
        print("\n[Aviso]: La carpeta de validación quedó vacía tras el filtrado de clases.")
        print("Dividiendo automáticamente un 10% del conjunto de entrenamiento para validación...")
        
        train_images = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if train_images:
            num_val = max(1, int(len(train_images) * 0.1))
            val_subset = random.sample(train_images, num_val)
            for img_name in val_subset:
                base_name = os.path.splitext(img_name)[0]
                shutil.move(os.path.join(train_img_dir, img_name), os.path.join(val_img_dir, img_name))
                lbl_name = base_name + '.txt'
                if os.path.exists(os.path.join(train_lbl_dir, lbl_name)):
                    shutil.move(os.path.join(train_lbl_dir, lbl_name), os.path.join(val_lbl_dir, lbl_name))
            print(f"Se reubicaron {num_val} imágenes de 'train' a 'val' de forma aleatoria.")
        else:
            print("Error crítico: Tampoco hay imágenes en 'train'. El dataset unificado quedó completamente vacío.")

    final_yaml_path = os.path.join(target_dataset_dir, "data.yaml")
    data_yaml_content = {
        'path': target_dataset_dir.replace('\\', '/'),
        'train': 'train/images',
        'val': 'val/images',
        'nc': len(UNIFIED_CLASSES),
        'names': UNIFIED_CLASSES
    }
    
    with open(final_yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data_yaml_content, f, default_flow_style=False)

    print("\nLimpiando carpetas temporales...")
    for _, temp_path in temp_dirs:
        safe_rmtree(temp_path)

    print("\n=== DATASET INTEGRADO Y UNIFICADO CON ÉXITO ===")
    print(f"Se creó la base de datos integrada en: {target_dataset_dir}")
    print(f"Clases unificadas entrenables: {UNIFIED_CLASSES}")
    print("Todo listo. Ya puedes iniciar el entrenamiento unificado ejecutando:")
    print(".\\venv\\Scripts\\python.exe train.py")

if __name__ == "__main__":
    merge_datasets()

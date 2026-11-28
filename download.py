import os
import sys
import shutil

def download_dataset():
    print("=== Descargador de Datasets de Roboflow para Kaylla ===")
    
    api_key = input("Introduce tu Roboflow API Key: ").strip()
    if not api_key:
        print("Error: Necesitas tu API Key de Roboflow para descargar estos datasets.")
        print("Regístrate gratis en Roboflow, ve a Settings -> Roboflow API y copia tu Private API Key.")
        sys.exit(1)

    print("\nSelecciona el dataset que deseas descargar para entrenar tu modelo:")
    print("1) COCO-Home Objects (Detector de objetos en casa/interiores)")
    print("   Workspace: objectdetection-uzld5 | Proyecto: coco-home-objects | Versión: 8")
    print("2) Street Objects (Detector de obstáculos viales/calle)")
    print("   Workspace: trt-p3dmy | Proyecto: street-objects | Versión: 3")
    print("3) Mapillary Model (Estructuras de calles y veredas)")
    print("   Workspace: class-bz1ka | Proyecto: mapillary-50bjc | Versión: 8")
    print("4) BDD100k Dataset (Peatones y vehículos en conducción urbana)")
    print("   Workspace: pedro-azevedo-3c9ol | Proyecto: bdd100k-3zgda | Versión: 5")
    
    choice = input("\nElige una opción (1, 2, 3 o 4): ").strip()
    
    datasets = {
        "1": {"workspace": "objectdetection-uzld5", "project": "coco-home-objects", "version": 8},
        "2": {"workspace": "trt-p3dmy", "project": "street-objects", "version": 3},
        "3": {"workspace": "class-bz1ka", "project": "mapillary-50bjc", "version": 8},
        "4": {"workspace": "pedro-azevedo-3c9ol", "project": "bdd100k-3zgda", "version": 5}
    }
    
    if choice not in datasets:
        print("Opción inválida. Saliendo...")
        sys.exit(1)
        
    selected = datasets[choice]
    
    try:
        from roboflow import Roboflow
        print(f"\nConectando a Roboflow para descargar '{selected['project']}' (Versión {selected['version']})...")
        rf = Roboflow(api_key=api_key)
        
        project = rf.workspace(selected["workspace"]).project(selected["project"])
        dataset = project.version(selected["version"]).download("yolov8")
        
        print("\nReorganizando carpetas para el entrenamiento...")
        target_dir = os.path.join(os.path.dirname(__file__), "dataset")
        
        if os.path.exists(target_dir):
            print("Limpiando dataset anterior...")
            shutil.rmtree(target_dir)
            
        shutil.move(dataset.location, target_dir)
        
        print(f"\n=== ÉXITO ===")
        print(f"Dataset descargado y ordenado correctamente en: {target_dir}")
        print("Todo listo. Ahora puedes iniciar el entrenamiento ejecutando:")
        print(".\\venv\\Scripts\\python.exe train.py")
        
    except ImportError:
        print("\nError: La librería 'roboflow' no está instalada.")
        print("Instálala ejecutando: .\\venv\\Scripts\\python.exe -m pip install roboflow")
    except Exception as e:
        print(f"\nOcurrió un error durante la descarga: {e}")

if __name__ == "__main__":
    download_dataset()

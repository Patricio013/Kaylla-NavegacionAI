# Exportación del modelo
import os
from ultralytics import YOLO

def export_model():
    print("=== Exportador de Modelos YOLOv8 a TFLite (Móvil) ===")
    
    default_pt_path = os.path.join(
        os.path.dirname(__file__), 
        "runs", "detect", "yolov8_navigation", "weights", "best.pt"
    )
    
    print(f"Ruta por defecto del modelo PyTorch: {default_pt_path}")
    pt_path = input("Introduce la ruta de tu best.pt (o presiona Enter para usar la de por defecto): ").strip()
    
    if not pt_path:
        pt_path = default_pt_path
        
    if not os.path.exists(pt_path):
        print(f"\nError: No se encontró el archivo de pesos en: {pt_path}")
        print("Por favor, asegúrate de haber completado el entrenamiento primero.")
        return

    print(f"\nCargando modelo PyTorch: {pt_path}...")
    model = YOLO(pt_path)

    print("\nFormatos de optimización de TFLite:")
    print("1) Float32 (Precisión completa - Mayor tamaño y peso, mayor precisión)")
    print("2) INT8 Cuantizado (Máxima velocidad - Menor tamaño, optimizado para procesadores móviles/NPU)")
    
    choice = input("Elige una opción (1 o 2): ").strip()
    
    print("\nIniciando exportación a TFLite...")
    
    if choice == "2":
        print("Exportando modelo cuantizado en formato INT8...")
        exported_path = model.export(format="tflite", int8=True)
    else:
        print("Exportando modelo flotante estándar Float32...")
        exported_path = model.export(format="tflite")

    print("\n=== Exportación Completada ===")
    print(f"El modelo optimizado de TFLite se guardó en la misma carpeta que tus pesos entrenados.")
    print("Busca el archivo '.tflite' (ej: 'best_saved_model/best_float32.tflite') y cópialo a tu proyecto de React Native.")

if __name__ == "__main__":
    export_model();

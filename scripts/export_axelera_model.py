import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exporta un modelo Ultralytics YOLO (.pt) al formato nativo de chips Axelera (.axm)."
    )
    parser.add_argument("model", type=Path, help="Ruta al archivo de pesos .pt de Ultralytics (ej. weights/yolov8n.pt)")
    parser.add_argument("--data", help="Dataset YAML opcional para calibración INT8")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fracción del dataset de calibración (default: 1.0)")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise ValueError(f"Ultralytics .pt model not found: {model_path}")

    from ultralytics import YOLO

    export_args = {
        "format": "axelera",
        "imgsz": 640,
        "batch": 1,
        "quantize": 8,
        "fraction": args.fraction,
    }
    if args.data:
        export_args["data"] = args.data
    output = YOLO(str(model_path)).export(**export_args)
    print(output)


if __name__ == "__main__":
    main()

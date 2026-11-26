import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

os.environ.setdefault("API_KEY", "test-api-key")

try:
    import pydantic_settings  # noqa: F401
except ModuleNotFoundError:
    fake_config = types.ModuleType("app.core.config")

    class _FallbackSettings:
        detection_inference_backend = "cpu"
        detection_model_path = "weights/yolov8n.pt"
        detection_axelera_model_path = None
        detection_confidence = 0.4
        detection_fallback_confidence = 0.15
        detection_iou = 0.45
        detection_person_class = 0
        vehicle_class_ids = {2, 3, 5, 7}
        min_image_width = 32
        min_image_height = 32
        enable_gpu = False
        log_level = "INFO"

    fake_config.settings = _FallbackSettings()
    sys.modules["app.core.config"] = fake_config

from app.services.detection_service import DetectionService
from app.services.inference_backends import create_backend, resolve_backend_config


class InferenceBackendsTests(unittest.TestCase):
    def setUp(self):
        DetectionService._instance = None

    def tearDown(self):
        DetectionService._instance = None

    def test_cpu_is_the_default_backend(self):
        with patch.dict(os.environ, {}, clear=True):
            config = resolve_backend_config("yolo-v8", "weights/yolov8n.pt")
        self.assertEqual(config.provider, "cpu")
        self.assertEqual(config.model_path.name, "yolov8n.pt")
        self.assertEqual(create_backend(config).provider, "cpu")

    def test_axelera_model_path_is_required(self):
        with patch.dict(
            os.environ,
            {"DETECTION_INFERENCE_BACKEND": "axelera-ultralytics"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "DETECTION_AXELERA_MODEL_PATH"):
                resolve_backend_config("yolo-v8", "weights/yolov8n.pt")

    def test_perceiver_env_var_fallback_supported(self):
        with patch.dict(
            os.environ,
            {
                "YOLO_V8_INFERENCE_BACKEND": "axelera-ultralytics",
                "YOLO_V8_AXELERA_MODEL_PATH": "weights/yolov8n_axelera_model",
            },
            clear=True,
        ):
            config = resolve_backend_config("yolo-v8", "weights/yolov8n.pt")
        self.assertEqual(config.provider, "axelera-ultralytics")
        self.assertEqual(config.model_path.name, "yolov8n_axelera_model")

    def test_unsupported_backend_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "not supported"):
            resolve_backend_config("yolo-v8", "weights/yolov8n.pt", provider="invalid-backend")

    def test_axelera_backend_validates_directory_and_axm_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "yolov8n_axelera_model"
            config = resolve_backend_config(
                "yolo-v8",
                "weights/yolov8n.pt",
                provider="axelera-ultralytics",
                axelera_model_path=str(model_dir),
            )
            backend = create_backend(config)

            with self.assertRaisesRegex(ValueError, "Axelera model directory not found"):
                backend.load(config)

            model_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaisesRegex(ValueError, "No .axm file found"):
                backend.load(config)

            (model_dir / "model.axm").write_bytes(b"axm")
            fake_yolo_instance = MagicMock()
            with patch("ultralytics.YOLO", return_value=fake_yolo_instance) as mock_yolo:
                loaded = backend.load(config)

            mock_yolo.assert_called_once_with(str(model_dir.resolve()))
            self.assertEqual(loaded.provider, "axelera-ultralytics")
            self.assertIs(loaded.runtime, fake_yolo_instance)

    def test_detection_service_uses_axelera_and_forces_imgsz_640(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "yolov8n_axelera_model"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "yolov8n.axm").write_bytes(b"axm")

            fake_box = MagicMock()
            fake_box.cls = [0]
            fake_box.conf = [0.91]
            fake_xyxy = MagicMock()
            fake_xyxy.tolist.return_value = [10.0, 20.0, 120.0, 220.0]
            fake_box.xyxy = [fake_xyxy]

            fake_result = MagicMock()
            fake_result.boxes = [fake_box]

            fake_yolo_instance = MagicMock()
            fake_yolo_instance.predict.return_value = [fake_result]

            env = {
                "DETECTION_INFERENCE_BACKEND": "axelera-ultralytics",
                "DETECTION_AXELERA_MODEL_PATH": str(model_dir),
            }
            with patch.dict(os.environ, env, clear=False):
                service = DetectionService.get_instance()
                self.assertTrue(service.model_loaded)
                self.assertEqual(service.provider, "axelera-ultralytics")

                with patch("ultralytics.YOLO", return_value=fake_yolo_instance):
                    image = Image.new("RGB", (640, 480))
                    detections = service.detect_persons(image)

                self.assertEqual(len(detections), 1)
                self.assertEqual(detections[0].object_type, "person")
                _, kwargs = fake_yolo_instance.predict.call_args
                self.assertEqual(kwargs["imgsz"], 640)


if __name__ == "__main__":
    unittest.main()

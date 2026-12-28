"""YOLO recognition. The detector has no track IDs or controller state."""
import os
import shutil
from pathlib import Path


def intel_gpu_name():
    """Return the Intel iGPU name when OpenVINO can compile for it."""
    try:
        import openvino as ov
    except ImportError:
        return None
    core = ov.Core()
    if "GPU" not in core.available_devices:
        return None
    return core.get_property("GPU", "FULL_DEVICE_NAME")


def openvino_weights(root, weights: Path) -> Path:
    """Export the .pt weights once into an OpenVINO model the iGPU can run."""
    cache = Path(root) / ".cache" / "openvino"
    cache.mkdir(parents=True, exist_ok=True)
    signature = f"{weights.stat().st_mtime_ns}:{weights.stat().st_size}"
    stamp_path = cache / f"{weights.stem}.stamp"
    folder = cache / f"{weights.stem}_openvino_model"
    xml = next(folder.glob("*.xml"), None) if folder.is_dir() else None
    if xml and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8") == signature:
        return folder
    if folder.exists():
        shutil.rmtree(folder)
    cached_pt = cache / weights.name
    shutil.copy2(weights, cached_pt)
    from ultralytics import YOLO

    # FP16 is the format the Intel GPU executes. Dynamic input follows the panel inference size.
    exported = YOLO(str(cached_pt)).export(format="openvino", dynamic=True, half=True)
    stamp_path.write_text(signature, encoding="utf-8")
    return Path(exported)


def inference_target(root, weights: Path):
    """CUDA when an NVIDIA GPU is present, otherwise the Intel iGPU, otherwise the CPU."""
    import torch

    if torch.cuda.is_available():
        return 0, "RTX 3060 / CUDA", weights
    name = intel_gpu_name()
    if name:
        try:
            return "intel:gpu", name, openvino_weights(root, weights)
        except Exception as error:
            return "cpu", f"CPU ({type(error).__name__}: {error})", weights
    return "cpu", "CPU", weights


class BalloonDetector:
    def __init__(self, root, source, inference_size):
        from detection_filter import is_excluded, load_regions

        os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".yolo"))
        from ultralytics import YOLO

        weights = root / "models/balloon.pt"
        if not weights.is_file():
            weights = root / "runs/balloon_yolov8n/weights/best.pt"
        if not weights.is_file():
            raise FileNotFoundError("Не найдены обученные веса детектора")
        self.device, self.device_name, model_path = inference_target(root, weights)
        self.model = YOLO(str(model_path), task="detect")
        self.inference_size = inference_size
        self.root = root
        self.source = source
        self.regions = None
        self._load_regions = load_regions
        self._is_excluded = is_excluded

    def detect(self, frame, threshold):
        if self.regions is None:
            self.regions = self._load_regions(self.root / "camera_exclusions.json", self.source, frame.shape)
        result = self.model.predict(frame, conf=threshold, iou=0.4, imgsz=self.inference_size,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes.data.cpu().tolist()
        return [{"box": box[:4], "confidence": box[-2]} for box in boxes
                if box[-2] >= threshold and not self._is_excluded(box[:4], frame.shape[:2], self.regions)]

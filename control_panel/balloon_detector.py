"""YOLO recognition. The detector has no track IDs or controller state."""
import os
import shutil
from pathlib import Path

# A balloon filling the frame is one object at this size. At 640 and 960 the same
# picture breaks into texture cells, and the cells on a person and furniture also pass.
COARSE_IMAGE_SIZE = 256
CLOSE_BALLOON_FRACTION = 0.12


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


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _size(box):
    return max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1])


def _contains(outer, inner, pad):
    width, height = _size(outer)
    cx, cy = _center(inner)
    return (outer[0] - width * pad) <= cx <= (outer[2] + width * pad) and (
        outer[1] - height * pad) <= cy <= (outer[3] + height * pad)


def fuse_balloon_boxes(coarse, fine, frame_shape):
    """Keep one box for a close balloon and the fine boxes that are somewhere else.

    The trained size still reports a distant balloon. Boxes on the close balloon's
    texture, and the small boxes on whoever is holding it, are not separate targets.
    """
    height, width = frame_shape[:2]
    large = []
    for detection in coarse:
        box_width, box_height = _size(detection["box"])
        if box_width < CLOSE_BALLOON_FRACTION * width or box_height < CLOSE_BALLOON_FRACTION * height:
            continue
        if box_height <= 0 or not 0.65 <= box_width / box_height <= 1.55:
            continue
        large.append(detection)
    if not large:
        return list(fine)
    kept = list(large)
    for detection in fine:
        box = detection["box"]
        box_width, box_height = _size(box)
        if box_width < CLOSE_BALLOON_FRACTION * width or box_height < CLOSE_BALLOON_FRACTION * height:
            continue
        if any(_contains(item["box"], box, 0.15) for item in large):
            continue
        kept.append(detection)
    return kept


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

    def _predict(self, frame, threshold, image_size):
        result = self.model.predict(frame, conf=threshold, iou=0.4, imgsz=image_size,
                                    device=self.device, verbose=False)[0]
        data = result.boxes.data if result.boxes is not None else []
        found = []
        for box in data.cpu().tolist():
            if len(box) < 5 or box[-2] < threshold:
                continue
            if self._is_excluded(box[:4], frame.shape[:2], self.regions):
                continue
            found.append({"box": [float(value) for value in box[:4]], "confidence": float(box[-2])})
        return found

    def detect(self, frame, threshold):
        if self.regions is None:
            self.regions = self._load_regions(self.root / "camera_exclusions.json", self.source, frame.shape)
        fine = self._predict(frame, threshold, self.inference_size)
        if self.inference_size == COARSE_IMAGE_SIZE:
            return fine
        coarse = self._predict(frame, threshold, COARSE_IMAGE_SIZE)
        return fuse_balloon_boxes(coarse, fine, frame.shape)

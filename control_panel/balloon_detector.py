"""YOLO recognition. The detector has no track IDs or controller state."""
import os



class BalloonDetector:
    def __init__(self, root, source, inference_size):
        import torch
        from detection_filter import is_excluded, load_regions

        os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".yolo"))
        from ultralytics import YOLO

        weights = root / "models/balloon.pt"
        if not weights.is_file():
            weights = root / "runs/balloon_yolov8n/weights/best.pt"
        if not weights.is_file():
            raise FileNotFoundError("Не найдены обученные веса детектора")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.device_name = "RTX 3060 / CUDA" if self.device == 0 else "CPU"
        self.model = YOLO(str(weights))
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

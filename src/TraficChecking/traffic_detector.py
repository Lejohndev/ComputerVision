import cv2
import re
import numpy as np
from ultralytics import YOLO
from config import Config
import time
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
import math
import supervision as sv
from datetime import datetime
import os
import torch
import ultralytics
ultralytics.utils.LOGGER.setLevel("ERROR")
# usuing object detection model from ultralytics

# Chuẩn hóa chuỗi ký tự nhận dạng từ OCR sang đúng định dạng biển số Việt Nam.
# Làm sạch và chuẩn hóa chuỗi ký tự từ mô hình OCR sang định dạng đúng của biển số Việt Nam.
# Sửa các lỗi OCR phổ biến (ví dụ O → 0, I → 1, B → 8, v.v.).
# Áp dụng các regex mẫu cho ô tô & xe máy (VD: 51F-87366, 86L4-50354).
def normalize_plate_vn(text: str) -> str:
    """
    Chuẩn hóa định dạng biển số xe Việt Nam (ô tô & xe máy)
    - Ô tô: 2 số + 1 chữ + 5–6 số (VD: 51F-87366)
    - Xe máy: 2 số + 1 chữ + 1 số + 5 số (VD: 86L4-50354)
    """
    if not text:
        return ""

    # Làm sạch ký tự lạ
    text = (text.upper()
        .replace(" ", "")
        .replace("_", "")
        .replace(".", "")
        .replace(":", "")
        .replace("–", "-")
        .replace("--", "-"))

    # Sửa lỗi OCR phổ biến
    text = (text
        .replace("O", "0")
        .replace("I", "1")
        .replace("B", "8")
        .replace("S", "5")
        .replace("Z", "2")
        .replace("G", "6")
        .replace("A", "4"))

    # Nếu có dấu '-' thì chuẩn hóa lại cấu trúc
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            head, tail = parts
            # Nếu phần sau ngắn hơn 4 chữ số → bỏ OCR sai
            tail = re.sub(r"\D", "", tail)  # chỉ giữ số
            if len(tail) < 4:
                # thêm số 0 phía trước cho đủ 4 chữ số
                tail = tail.zfill(4)
            # nếu phần đầu thiếu số → thêm tạm '1' cuối
            if not re.match(r"^\d{2}[A-Z]", head):
                head = "1" + head
            return f"{head}-{tail}"
        else:
            text = "".join(parts)

    # Ô tô: 2 số + 1 chữ + 5–6 số
    m = re.match(r"^(\d{2}[A-Z])(\d{5,6})$", text)
    if m:
        return f"{m[1]}-{m[2]}"

    # Xe máy: 2 số + 1 chữ + 1 số + 5 số
    m = re.match(r"^(\d{2}[A-Z]\d)(\d{5})$", text)
    if m:
        return f"{m[1]}-{m[2]}"

    # Nếu dạng chưa đúng mà có thể sửa → thử tách hợp lý
    # ví dụ: 47F7685 -> 47F7-68500
    if re.match(r"^\d{2}[A-Z]\d{3,6}$", text):
        head = text[:4]
        tail = text[4:]
        if len(tail) < 5:
            tail = tail.zfill(5)
        return f"{head}-{tail}"
    return text

class TrafficViolationDetector:
    
    #Khởi tạo tất cả mô hình YOLO, tham số cấu hình, bộ theo dõi (ByteTrack), và các biến cần
    def __init__(self):
        self.config = Config()
        self.vehicle_model = YOLO(self.config.YOLO_MODEL)
        self.helmet_model = YOLO(self.config.HELMET_MODEL)
        self.helmet_state = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚙️ Đang sử dụng thiết bị: {self.device}")
  
        # Load models (vehicle / helmet / plate detect / plate rec)
        self.helmet_model = YOLO(self.config.HELMET_MODEL, verbose=False)
        self.plate_detector = YOLO(self.config.DETECT_MODEL_PATH, verbose=False)
        
        # --- Biển số ---
        # Đây là 2 mô hình YOLO riêng: một để phát hiện vùng biển số, một để đọc chữ.
        self.plate_detect_model = YOLO(self.config.DETECT_MODEL_PATH) # model nhận diện vùng biển số
        self.plate_rec_model = YOLO(self.config.REC_MODEL_PATH) # model OCR ký tự biển
        
        # Ép tất cả model chạy trên GPU
        self.vehicle_model.to(self.device)
        self.helmet_model.to(self.device)
        self.plate_detect_model.to(self.device)
        self.plate_rec_model.to(self.device)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚙️ Using device for plate recognition: {self.device}")
 
  
  # Khởi tạo ByteTrack tracker (support multiple supervision versions)
        try:
            # Preferred/common signature
            self.tracker = sv.ByteTrack(
                track_thresh=0.2,   # ngưỡng confidence để track
                match_thresh=0.7,    # ngưỡng IOU matching
                frame_rate=self.config.FPS
            )
        except TypeError:
            try:
                # Alternate signatures seen in some versions
                self.tracker = sv.ByteTrack(
                     track_thresh=0.2,    # ngưỡng thấp hơn để không bỏ lỡ xe nhỏ xa
                     match_thresh=0.7,     # yêu cầu IOU cao để tránh gán nhầm
                     track_buffer=90,      # giữ ID nếu YOLO mất detection tạm thời
                     frame_rate=self.config.FPS
)
            except TypeError:
                try:
                    # Minimal constructor fallback
                    self.tracker = sv.ByteTrack()
                except Exception as e:
                    # If ByteTrack cannot be constructed, set to None and continue (tracking disabled)
                    print(f"Warning: could not initialize ByteTrack tracker: {e}")
                    self.tracker = None
        # Track vehicles across frames: each track stores bbox, centroid, missing_frames and position history
        self.vehicle_tracks = {}  # track_id -> { 'bbox':..., 'centroid':(...), 'missing':int, 'positions':deque }
        self.track_id_counter = 0

        # Violation tracking
        self.violations = []
        self.violation_history = deque(maxlen=100)

    
       


        # plate recognition parameters (from config or defaults)
        self.CONF_DETECT = getattr(self.config, "CONF_DETECT", 0.30)
        self.CONF_REC = getattr(self.config, "CONF_REC", 0.20)
        self.IOU_NMS = getattr(self.config, "IOU_NMS", 0.45)
        self.MIN_AREA = getattr(self.config, "MIN_AREA", 500)
        self.EMA_ALPHA = getattr(self.config, "EMA_ALPHA", 0.4)
        self.MAX_HISTORY = getattr(self.config, "MAX_HISTORY", 10)
        self.STABLE_THRESHOLD = getattr(self.config, "STABLE_THRESHOLD", 5)
        self.TRACK_LOST_TOLERANCE = getattr(self.config, "TRACK_LOST_TOLERANCE", 10)

        # Speed calculation kept per-track inside vehicle_tracks


    # Tăng chất lượng hình ảnh biển số để OCR chính xác hơn.
    # Sử dụng CLAHE + Gaussian Blur + Unsharp Mask.
    # Kỹ thuật: CLAHE (tăng tương phản cục bộ) + làm nét (unsharp mask).
    def enhance_plate(self, img):
        """Enhance plate crop for OCR: CLAHE + unsharp."""
        if img is None or img.size == 0:
            return img
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception:
            # If already gray or unusual shape
            gray = img.copy()
            if len(gray.shape) == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(gray)
        blur = cv2.GaussianBlur(l, (3, 3), 0)
        sharp = cv2.addWeighted(l, 1.5, blur, -0.5, 0)
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    #Phát hiện tất cả các phương tiện trong khung hình (car, truck, bus, motorcycle).        
    def detect_vehicles(self, frame):
        """Detect vehicles in frame using YOLO"""
        # Use very low confidence threshold to catch motorcycles
        min_conf = min(0.25, self.config.MOTORCYCLE_CONFIDENCE_THRESHOLD)

        # Respect ROI from config: crop frame before detection to limit area
        h, w = frame.shape[:2]
        roi = getattr(self.config, 'ROI', (0.0, 0.35, 1.0, 0.95))
        roi_relative = getattr(self.config, 'ROI_RELATIVE', True)
        if roi_relative:
            x1 = int(roi[0] * w)
            y1 = int(roi[1] * h)
            x2 = int(roi[2] * w)
            y2 = int(roi[3] * h)
        else:
            x1, y1, x2, y2 = roi
            # clamp
            x1 = max(0, min(w - 1, int(x1)))
            x2 = max(0, min(w, int(x2)))
            y1 = max(0, min(h - 1, int(y1)))
            y2 = max(0, min(h, int(y2)))

        if x2 <= x1 or y2 <= y1:
            roi_frame = frame
            roi_offset = (0, 0)
        else:
            roi_frame = frame[y1:y2, x1:x2]
            roi_offset = (x1, y1)

        # Tăng kích thước ảnh đầu vào để YOLO có thêm chi tiết
        try:
            results = self.vehicle_model.predict(roi_frame, device=self.device, conf=0.25, imgsz=640, verbose=False)
        except Exception:
            results = self.vehicle_model.predict(roi_frame, device=self.device, conf=0.25, imgsz=640, verbose=False)

        vehicles = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = box.conf[0].cpu().numpy()
                    
                    # Filter for vehicle classes only
                    if class_id in self.config.VEHICLE_CLASSES:
                        # Use different thresholds for different vehicle types
                        if class_id == self.config.MOTORCYCLE_CLASS_ID:
                            if confidence < self.config.MOTORCYCLE_CONFIDENCE_THRESHOLD:
                                continue
                        else:
                            if confidence < self.config.CONFIDENCE_THRESHOLD:
                                continue
                        
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        # Map detection back to full-frame coordinates using roi_offset
                        x1 = int(bx1 + roi_offset[0])
                        y1 = int(by1 + roi_offset[1])
                        x2 = int(bx2 + roi_offset[0])
                        y2 = int(by2 + roi_offset[1])
                        
                        vehicles.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': self.config.VEHICLE_CLASSES[class_id]
                        })
        
        return vehicles
    
    def get_head_region(self, bbox, frame_shape):
        """Tính toán vùng đầu từ box xe máy - Cải thiện để chính xác hơn"""
        x1, y1, x2, y2 = bbox
        fh, fw = frame_shape[:2]
        width = x2 - x1
        height = y2 - y1

        # Cải thiện tính toán vùng đầu - tập trung vào phần trên của xe máy
        # Điều chỉnh để phù hợp với góc camera từ trên xuống
        head_y1 = max(0, int(y1 - 0.4 * height))   # ↑ cao hơn một chút
        head_y2 = int(y1 + 0.4 * height)           # ↓ lấy phần trên của xe

        # Mở rộng vùng ngang một chút để không bỏ lỡ đầu
        head_x1 = max(0, int(x1 + 0.05 * width))   # bó hẹp ít hơn
        head_x2 = min(fw, int(x2 - 0.05 * width))
        
        # Đảm bảo vùng đầu có kích thước tối thiểu
        min_width = 100

        min_height = 100
        if (head_x2 - head_x1) < min_width:
            center_x = (head_x1 + head_x2) // 2
            head_x1 = max(0, center_x - min_width // 2)
            head_x2 = min(fw, center_x + min_width // 2)
        if (head_y2 - head_y1) < min_height:
            center_y = (head_y1 + head_y2) // 2
            head_y1 = max(0, center_y - min_height // 2)
            head_y2 = min(fh, center_y + min_height // 2)
            
        return [head_x1, head_y1, head_x2, head_y2]
    
    def detect_helmets(self, frame, vehicle_bbox,plate_bbox=None, draw=True):
        """
        Phát hiện Helmet / No Helmet trong vùng đầu người lái xe máy
        và vẽ box kết quả trực tiếp lên khung hình.

        Trả về:
        - True: nếu phát hiện No Helmet hoặc không có Helmet
        - False: nếu phát hiện có Helmet
        """
    # 1. Tính toán vùng đầu
        head_bbox = self.get_head_region(vehicle_bbox, frame.shape)
        hx1, hy1, hx2, hy2 = head_bbox

    # 2. Crop ROI vùng đầu
        roi = frame[hy1:hy2, hx1:hx2]
        if roi.size == 0:
            return False

    # 3. Chạy model helmet.pt với confidence thấp hơn để tránh miss detection
        results = self.helmet_model(roi, conf=0.3, imgsz=224)
        has_helmet = False
        has_no_helmet = False
        helmet_confidence = 0.0
        no_helmet_confidence = 0.0

    # 4. Duyệt qua các detection

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()

            # Map box trở lại frame gốc
                bx1 += hx1
                bx2 += hx1
                by1 += hy1
                by2 += hy1

                color = (0, 255, 0) if cls == 0 else (0, 0, 255)
                label = f"{'Helmet' if cls == 0 else 'No Helmet'} {conf:.2f}"

            # Vẽ box
                if draw:
                    cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), color, 2)
                    cv2.putText(frame, label, (int(bx1), int(by1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if cls == 0:
                    has_helmet = True
                    helmet_confidence = max(helmet_confidence, conf)
                elif cls == 1:
                    has_no_helmet = True
                    no_helmet_confidence = max(no_helmet_confidence, conf)

        # 5. Nếu có biển số → vẽ thêm box
        if plate_bbox is not None:
            px1, py1, px2, py2 = plate_bbox
            cv2.rectangle(frame, (int(px1), int(py1)), (int(px2), int(py2)), (255, 255, 0), 2)
            cv2.putText(frame, "Plate", (int(px1), int(py1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    # 5. Logic xác định vi phạm được cải thiện
        if has_helmet and helmet_confidence > 0.4:
             # Nếu phát hiện mũ bảo hiểm với confidence cao, không vi phạm
             return False
        
        # Nếu phát hiện No Helmet với confidence cao
        elif has_no_helmet and no_helmet_confidence > 0.4:
             # Vi phạm rõ ràng
             return True
        
        # Trường hợp không phát hiện thấy gì cả hoặc confidence thấp
        else:
             # Trả về False (KHÔNG VI PHẠM) để tránh false positive
             # Chỉ báo vi phạm khi có bằng chứng rõ ràng
             return False
    
  
  
    def track_vehicles(self, vehicles, frame=None):
        """Tracking bằng ByteTrack để giữ ID ổn định
        'frame' is optional and only used by some tracker implementations; default is None.
        """

        # Chuyển YOLO detections thành dạng supervision Detections
        xyxy = []
        confidences = []
        class_ids = []

        for v in vehicles:
            x1, y1, x2, y2 = v['bbox']
            xyxy.append([x1, y1, x2, y2])
            confidences.append(v['confidence'])
            name = v['class_name']
            found = None
            for k, nm in self.config.VEHICLE_CLASSES.items():
                if nm == name:
                    found = k
                    break
            if found is None:
                found = 0
            class_ids.append(list(self.config.VEHICLE_CLASSES.keys())[list(self.config.VEHICLE_CLASSES.values()).index(v['class_name'])])

        if len(xyxy) == 0:
            detections = sv.Detections.empty()
        else:
            detections = sv.Detections(
                xyxy=np.array(xyxy),
                confidence=np.array(confidences),
                class_id=np.array(class_ids)
        )

        # Cập nhật tracker using ByteTrack if available; otherwise fall back to centroid tracker
        if self.tracker is not None and hasattr(self.tracker, 'update_with_detections'):
            try:
                # some supervision versions provide update_with_detections(detections, frame)
                if hasattr(self.tracker, "update_with_detections"):
                    tracks = self.tracker.update_with_detections(detections)
                elif hasattr(self.tracker, "update"):
                    # Some implementations expect detections object only
                    tracks = self.tracker.update(detections)
                else:
                    # unknown interface
                    tracks = None
                # Trả về dictionary ID giống như hệ thống cũ
                current_tracks = {}
                for i in range(len(tracks.xyxy)):
                    x1, y1, x2, y2 = map(int, tracks.xyxy[i])
                    track_id = int(tracks.tracker_id[i])
                    class_name = self.config.VEHICLE_CLASSES.get(int(tracks.class_id[i]), "unknown")
                    current_tracks[track_id] = {
                        'bbox': [x1, y1, x2, y2],
                        'class_name': class_name,
                        'confidence': float(tracks.confidence[i])
                    }

                return current_tracks
            except Exception as e:
                print(f"Warning: ByteTrack update failed, falling back to centroid tracker: {e}")
                # continue to centroid-based tracker below
                pass

        """Centroid-based tracker with persistence and appearance + motion cues to reduce ID switching.
        Uses simple histogram appearance matching, a lightweight Kalman-like predictor, and a short
        deleted-track buffer for re-identification.
        """
        # Build list of detections with centroids and optional histograms
        detections = []  # (bbox, centroid, raw_vehicle, hist)
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle['bbox']
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            hist = None
            if frame is not None and 0 <= x1 < x2 and 0 <= y1 < y2:
                try:
                    hist = self.compute_histogram(frame, (x1, y1, x2, y2))
                except Exception:
                    hist = None
            detections.append((vehicle['bbox'], (cx, cy), vehicle, hist))

        # Use Hungarian (optimal) assignment between predicted track centroids and detections
        matched_tracks = set()
        unmatched_detections = []

        if len(self.vehicle_tracks) > 0 and len(detections) > 0:
            track_ids = list(self.vehicle_tracks.keys())

            # Predict centroids using either simple Kalman-like state or linear extrapolation
            predicted_centroids = []
            for tid in track_ids:
                track = self.vehicle_tracks[tid]
                kf = track.get('kalman')
                if kf is not None:
                    pred = (int(kf['x'] + kf.get('vx', 0)), int(kf['y'] + kf.get('vy', 0)))
                else:
                    hist = track.get('centroid_history')
                    if hist and len(hist) >= 2:
                        last = hist[-1]
                        prev = hist[-2]
                        pred = (int(last[0] + (last[0] - prev[0])), int(last[1] + (last[1] - prev[1])))
                    else:
                        if 'centroid' in track and track['centroid'] is not None:
                            pred = track['centroid']
                        else:
                            bx = track.get('bbox') or [0, 0, 0, 0]
                            pred = (int((bx[0] + bx[2]) / 2), int((bx[1] + bx[3]) / 2))
                predicted_centroids.append(pred)

            det_centroids = [det[1] for det in detections]
            det_hists = [det[3] for det in detections]

            # Cost matrix: combine distance, IoU and appearance (histogram) similarity
            height, width = 1080, 1920
            diag = math.hypot(width, height)
            cost = np.zeros((len(predicted_centroids), len(det_centroids)), dtype=float)
            for i, p in enumerate(predicted_centroids):
                for j, d in enumerate(det_centroids):
                    dist = np.hypot(p[0] - d[0], p[1] - d[1])
                    det_bbox = detections[j][0]
                    det_hist = detections[j][3]
                    track_bbox = self.vehicle_tracks[track_ids[i]].get('bbox') if track_ids[i] in self.vehicle_tracks else None
                    iou_term = 1.0
                    if track_bbox is not None and det_bbox is not None:
                        iou_term = 1.0 - self.calculate_iou(track_bbox, det_bbox)

                    # Appearance term via Bhattacharyya distance
                    hist_term = 0.0
                    track_hist = self.vehicle_tracks[track_ids[i]].get('hist')
                    if det_hist is not None and track_hist is not None:
                        try:
                            bh = cv2.compareHist(track_hist, det_hist, cv2.HISTCMP_BHATTACHARYYA)
                            hist_term = min(1.0, max(0.0, bh))
                        except Exception:
                            hist_term = 0.0

                    # Weighted combination
                    w_dist, w_iou, w_hist = 0.6, 0.25, 0.15
                    cost[i, j] = (w_dist * (dist / max(1.0, diag))) + (w_iou * iou_term) + (w_hist * hist_term)

            row_ind, col_ind = linear_sum_assignment(cost)

            assigned_detections = set()
            assigned_tracks = set()

            for r, c in zip(row_ind, col_ind):
                track_id = track_ids[r]
                det_bbox, det_centroid, raw_vehicle, det_hist = detections[c]
                p = predicted_centroids[r]
                d = det_centroids[c]
                dist_px = np.hypot(p[0] - d[0], p[1] - d[1])
                if dist_px <= self.config.MAX_TRACK_DISTANCE:
                    # Update matched track
                    track = self.vehicle_tracks[track_id]
                    track['bbox'] = det_bbox
                    if 'centroid_history' not in track:
                        cs_window = getattr(self.config, 'CENTROID_SMOOTHING_WINDOW', 5)
                        track['centroid_history'] = deque(maxlen=cs_window)
                    track['centroid_history'].append(det_centroid)
                    hist_ch = track['centroid_history']
                    smoothed = (int(sum([c0[0] for c0 in hist_ch]) / len(hist_ch)), int(sum([c0[1] for c0 in hist_ch]) / len(hist_ch)))
                    track['centroid'] = smoothed
                    # Update Kalman-like state
                    if 'kalman' not in track:
                        track['kalman'] = {'x': smoothed[0], 'y': smoothed[1], 'vx': 0.0, 'vy': 0.0}
                    else:
                        kf = track['kalman']
                        vx = (smoothed[0] - kf['x'])
                        vy = (smoothed[1] - kf['y'])
                        kf['vx'] = 0.6 * kf.get('vx', 0.0) + 0.4 * vx
                        kf['vy'] = 0.6 * kf.get('vy', 0.0) + 0.4 * vy
                        kf['x'] = smoothed[0]
                        kf['y'] = smoothed[1]
                        track['kalman'] = kf
                    # Update appearance
                    if det_hist is not None:
                        track['hist'] = det_hist
                    track['missing'] = 0
                    track['hits'] = track.get('hits', 0) + 1
                    if not track.get('confirmed', False) and track['hits'] >= getattr(self.config, 'TRACK_CONFIRMATION_FRAMES', 3):
                        track['confirmed'] = True
                    matched_tracks.add(track_id)
                    assigned_detections.add(c)
                    assigned_tracks.add(track_id)
                    track['class_name'] = raw_vehicle.get('class_name')
                    track['confidence'] = raw_vehicle.get('confidence')
                    track['raw'] = raw_vehicle

                    matched_tracks.add(track_id)
                    assigned_detections.add(c)
                    assigned_tracks.add(track_id)
                else:
                    # Do not mark detection as assigned if it's too far; it remains unmatched
                    pass

            # Any detection indices not assigned are unmatched
            for idx, det in enumerate(detections):
                if idx not in assigned_detections:
                    unmatched_detections.append(det)

        else:
            # No existing tracks: all detections are unmatched (create new tracks)
            unmatched_detections = detections[:]

        # Create new tracks for unmatched detections (each detection now has hist)
        for det_bbox, det_centroid, raw_vehicle, det_hist in unmatched_detections:
            self.track_id_counter += 1
            cs_window = getattr(self.config, 'CENTROID_SMOOTHING_WINDOW', 5)
            # New tracks start unconfirmed; require several hits to confirm to reduce churn
            self.vehicle_tracks[self.track_id_counter] = {
                'bbox': det_bbox,
                'centroid': det_centroid,
                'centroid_history': deque([det_centroid], maxlen=cs_window),
                'missing': 0,
                'hits': 1,
                'confirmed': False,
                'positions': deque(maxlen=30),
                'frame_numbers': deque(maxlen=30),
                'class_name': raw_vehicle.get('class_name'),
                'confidence': raw_vehicle.get('confidence'),
                'raw': raw_vehicle,
                'hist': det_hist,
                'kalman': {'x': det_centroid[0], 'y': det_centroid[1], 'vx': 0.0, 'vy': 0.0}
            }

        # Increase missing frame count for unmatched tracks
        tracks_to_delete = []
        for track_id, track in list(self.vehicle_tracks.items()):
            if track_id not in matched_tracks:
                track['missing'] = track.get('missing', 0) + 1
                # decay hits if missing for a frame (prevents confirming intermittent detections)
                if track.get('missing', 0) > 0:
                    track['hits'] = max(0, track.get('hits', 0) - 1)
            # Remove tracks that have been missing for too long
            if track.get('missing', 0) > self.config.MAX_MISSING_FRAMES:
                tracks_to_delete.append(track_id)

        # Move deleted tracks into a short buffer for re-identification
        if not hasattr(self, 'deleted_tracks'):
            self.deleted_tracks = {}
        for tid in tracks_to_delete:
            meta = self.vehicle_tracks.get(tid, {})
            self.deleted_tracks[tid] = {
                'hist': meta.get('hist'),
                'hits': meta.get('hits', 0),
                'confirmed': meta.get('confirmed', False),
                'last_seen': time.time()
            }
            # limit buffer size
            if len(self.deleted_tracks) > 50:
                oldest = sorted(self.deleted_tracks.items(), key=lambda x: x[1].get('last_seen'))[0][0]
                del self.deleted_tracks[oldest]
            del self.vehicle_tracks[tid]

        # Build return structure similar to previous interface: track_id -> raw vehicle info plus bbox
        current_tracks = {}
        for track_id, track in self.vehicle_tracks.items():
            # Only expose confirmed tracks to reduce ID churn
            if not track.get('confirmed', False):
                continue
            # Ensure bbox is ints
            bbox = [int(v) for v in track['bbox']]
            current_tracks[track_id] = {
                'bbox': bbox,
                'class_name': track.get('class_name', 'unknown'),
                'confidence': track.get('confidence', 0.0)
            }

        return current_tracks
    
    #Tính toán Intersection over Union (IoU) giữa 2 bounding boxes — dùng để khớp hoặc so sánh độ trùng.
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union of two bounding boxes"""
        x1_max = max(box1[0], box2[0])
        y1_max = max(box1[1], box2[1])
        x2_min = min(box1[2], box2[2])
        y2_min = min(box1[3], box2[3])
        
        if x2_min <= x1_max or y2_min <= y1_max:
            return 0.0
        
        intersection = (x2_min - x1_max) * (y2_min - y1_max)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    # Sắp xếp ký tự theo tọa độ trái-phải (1 dòng) hoặc trên-dưới (biển 2 hàng).
    def sort_plate_characters(self, boxes_rec, labels_rec, names):
        """
        Sắp xếp ký tự trong biển số dựa theo vị trí.
        Hỗ trợ 1 hoặc 2 hàng, xử lý tốt cho biển VN dạng 51F-87366.
        """

        if len(boxes_rec) == 0:
            return ""

        boxes = np.array(boxes_rec)
        labels = np.array(labels_rec)

        # Trung tâm Y của mỗi ký tự
        centers_y = (boxes[:, 1] + boxes[:, 3]) / 2

        # --- Thử chia thành 2 hàng bằng clustering (nếu có sklearn) ---
        try:
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=2, n_init='auto', random_state=0).fit(centers_y.reshape(-1, 1))
            cluster_labels = kmeans.labels_
            # Sắp xếp để hàng trên là cluster có y nhỏ hơn
            order = np.argsort([centers_y[cluster_labels == i].mean() for i in range(2)])
            line_map = {order[0]: "upper", order[1]: "lower"}
            groups = {"upper": [], "lower": []}
            for b, lbl, cl in zip(boxes, labels, cluster_labels):
                groups[line_map[cl]].append((b, lbl))
        except Exception:
            # --- fallback nếu không có sklearn ---
            height = boxes[:, 3].max() - boxes[:, 1].min()
            width = boxes[:, 2].max() - boxes[:, 0].min()
            is_two_line = (height / max(1.0, width)) > 0.4
            mid_y = np.median(centers_y)
            groups = {"upper": [], "lower": []}
            for b, lbl in zip(boxes, labels):
                cy = (b[1] + b[3]) / 2
                (groups["upper"] if cy < mid_y else groups["lower"]).append((b, lbl))
            if not is_two_line:
                groups["upper"].extend(groups["lower"])
                groups["lower"] = []

        # --- Sắp xếp từng hàng từ trái sang phải ---
        text_up = "".join([names[int(lbl)] for _, lbl in sorted(groups["upper"], key=lambda x: x[0][0])])
        text_down = "".join([names[int(lbl)] for _, lbl in sorted(groups["lower"], key=lambda x: x[0][0])])

        # --- Ghép hai hàng ---
        if text_down:
            result = f"{text_up}-{text_down}"
        else:
            result = text_up

        # --- Làm sạch ký tự: bỏ trùng, lọc lỗi OCR ---
        import re
        result = re.sub(r"[^A-Z0-9\-]", "", result)  # bỏ ký tự lạ
        result = result.replace("--", "-").strip("-")

        return result

    # ----------------------------
    # Update plate info for a given vehicle track
    # ----------------------------
    def update_plate_tracks(self, track_id, vehicle_bbox, frame):
        
        #   Hàm này xử lý toàn bộ pipeline nhận diện biển số cho từng phương tiện.
        #   - Input: ID xe đang được theo dõi, bounding box của xe, và khung hình hiện tại.
        #   - Output: tọa độ biển số (plate_bbox) và chuỗi biển số ổn định (plate_stable_text)
            
        # =========================================
        # 1️⃣ GIỚI HẠN TẦN SUẤT NHẬN DIỆN BIỂN SỐ
        # =========================================
        # (Không cần chạy OCR cho mỗi frame → giảm tải tính toán)
        if track_id not in self.vehicle_tracks:
            self.vehicle_tracks[track_id] = {}  # tạo bản ghi theo dõi mới nếu chưa có

        
        if 'plate_frame_skip' not in self.vehicle_tracks[track_id]:
            self.vehicle_tracks[track_id]['plate_frame_skip'] = 0

        self.vehicle_tracks[track_id]['plate_frame_skip'] += 1
        if self.vehicle_tracks[track_id]['plate_frame_skip'] < 3:
            # Nếu chưa đủ 3 frame → bỏ qua nhận diện lần này
            return (
                self.vehicle_tracks[track_id].get('plate_bbox', None), 
                self.vehicle_tracks[track_id].get('plate_stable_text', "")
            )
        self.vehicle_tracks[track_id]['plate_frame_skip'] = 0  # reset đếm

        # =========================================
        # 2️⃣ CẮT ẢNH XE TỪ KHUNG HÌNH
        # =========================================
        x1, y1, x2, y2 = vehicle_bbox
        h, w = frame.shape[:2]
        # Giới hạn toạ độ tránh lỗi tràn khung hình
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return None, ""
        
        vehicle_crop = frame[y1:y2, x1:x2] # vùng xe được crop
        if vehicle_crop.size == 0:
            return None, ""

        # =========================================
        # 3️⃣ PHÁT HIỆN VÙNG BIỂN SỐ TRONG ẢNH XE
        # =========================================
        try:
            results_detect = self.plate_detect_model.predict(
                vehicle_crop, device=self.device,
                conf=self.CONF_DETECT, 
                iou=self.IOU_NMS,
                imgsz=640, 
                augment=True, 
                verbose=False
            )
        except Exception:
            # Nếu lỗi, chạy lại với cấu hình tối giản hơn
            results_detect = self.plate_detect_model.predict(
                vehicle_crop, 
                device=self.device,
                conf=self.CONF_DETECT, 
                iou=self.IOU_NMS,
                imgsz=640, 
                verbose=False
            )

        # Duyệt qua các kết quả phát hiện để lấy vùng biển số có độ tin cậy cao nhất
        plate_detections = []
        for res in results_detect:
            if getattr(res, "boxes", None) is None:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.zeros(len(boxes))
            for b, c in zip(boxes, confs):
                px1, py1, px2, py2 = map(int, b[:4])
                
                # Giới hạn lại trong khung crop xe
                px1 = max(0, px1)
                py1 = max(0, py1)
                px2 = min(vehicle_crop.shape[1] - 1, px2)
                py2 = min(vehicle_crop.shape[0] - 1, py2)
                
                # Loại bỏ các vùng quá nhỏ (nhiễu)
                if (px2 - px1) * (py2 - py1) < self.MIN_AREA:
                    continue
                
                # Chuyển tọa độ vùng biển số về toàn khung hình
                plate_detections.append(
                    (x1 + px1, y1 + py1, x1 + px2, y1 + py2, float(c))
                )

        # =========================================
        # 4️⃣ XỬ LÝ KHI KHÔNG PHÁT HIỆN ĐƯỢC BIỂN SỐ
        # =========================================
        if not plate_detections:
            # increment last_seen for this track's plate
            track = self.vehicle_tracks.get(track_id, {})
            if track:
                track['plate_last_seen'] = track.get('plate_last_seen', 0) + 1
                if track['plate_last_seen'] > self.TRACK_LOST_TOLERANCE:
                    track['plate_stable_text'] = ""
            return None, ""

        # =========================================
        # 5️⃣ LỰA CHỌN VÙNG BIỂN SỐ TỐT NHẤT
        # =========================================
        plate_detection = max(plate_detections, key=lambda x: x[4])
        px1, py1, px2, py2, pconf = plate_detection

        # Tạo track nếu chưa tồn tại (đảm bảo dữ liệu biển gắn với xe)
        if track_id not in self.vehicle_tracks:
            # create minimal track if missing
            self.vehicle_tracks[track_id] = {
                'bbox': vehicle_bbox,
                'centroid': ((vehicle_bbox[0] + vehicle_bbox[2]) // 2, (vehicle_bbox[1] + vehicle_bbox[3]) // 2),
                'centroid_history': deque(maxlen=5),
                'positions': deque(maxlen=30),
                'frame_numbers': deque(maxlen=30),
                'plate_bbox': None,
                'plate_text_hist': [],
                'plate_stable_text': "",
                'plate_last_seen': 0
            }
        track = self.vehicle_tracks[track_id]

        # =========================================
        # 6️⃣ LÀM MƯỢT BOUNDING BOX BIỂN SỐ (EMA FILTER)
        # =========================================
        new_bbox = np.array([px1, py1, px2, py2], dtype=float)
        if track.get('plate_bbox') is not None:
            old_bbox = np.array(track['plate_bbox'], dtype=float)
            # Bộ lọc mượt Exponential Moving Average để giảm rung
            smooth = old_bbox * (1.0 - self.EMA_ALPHA) + new_bbox * self.EMA_ALPHA
            track['plate_bbox'] = tuple(map(int, smooth))
        else:
            # Nếu lần đầu thấy biển → khởi tạo luôn
            track['plate_bbox'] = (int(px1), int(py1), int(px2), int(py2))
            track['plate_text_hist'] = []
            track['plate_stable_text'] = ""
            track['plate_last_seen'] = 0

        track['plate_last_seen'] = 0 # reset bộ đếm "mất dấu"
        
        # =========================================
        # 7️⃣ CẮT BIỂN SỐ & NHẬN DIỆN KÝ TỰ (OCR)
        # =========================================
        pbx1, pby1, pbx2, pby2 = track['plate_bbox']
        # Giới hạn trong khung hình chính
        pbx1, pby1 = max(0, pbx1), max(0, pby1)
        pbx2, pby2 = min(w - 1, pbx2), min(h - 1, pby2)
        if pbx2 <= pbx1 or pby2 <= pby1:
            return track['plate_bbox'], track.get('plate_stable_text', "")

        plate_crop = frame[pby1:pby2, pbx1:pbx2]
        if plate_crop.size == 0:
            return track['plate_bbox'], track.get('plate_stable_text', "")

        # Tiền xử lý ảnh biển để OCR dễ đọc hơn
        plate_pre = self.enhance_plate(plate_crop)

        # Nhận diện ký tự từ model plate_rec_model (YOLO OCR)
        try:
            rec_results = self.plate_rec_model.predict(
                plate_pre, device=self.device, conf=self.CONF_REC, imgsz=320, verbose=False
            )
        except Exception:
            rec_results = self.plate_rec_model.predict(
                plate_pre, device=self.device, conf=self.CONF_REC, imgsz=160, verbose=False
            )

        # Lấy ký tự từ kết quả nhận diện
        text = ""
        for r in rec_results:
            if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
                continue
            boxes_rec = r.boxes.xyxy.cpu().numpy()
            labels_rec = r.boxes.cls.cpu().numpy()
            text = self.sort_plate_characters(boxes_rec, labels_rec, r.names)
            break

        # Chuẩn hóa ký tự sang định dạng biển VN hợp lệ
        text = normalize_plate_vn(text)


        try:
            rec_results = self.plate_rec_model.predict(plate_pre, device=self.device, conf=self.CONF_REC, imgsz=320, verbose=False)
        except Exception:
            rec_results = self.plate_rec_model.predict(plate_pre, device=self.device, conf=self.CONF_REC, imgsz=160, verbose=False)

        text = ""
        for r in rec_results:
            if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
                continue
            boxes_rec = r.boxes.xyxy.cpu().numpy()
            labels_rec = r.boxes.cls.cpu().numpy()
            text = self.sort_plate_characters(boxes_rec, labels_rec, r.names)
            break

        # =========================================
        # 8️⃣ ỔN ĐỊNH KẾT QUẢ NHẬN DIỆN (HISTORY + MAJORITY VOTE)
        # =========================================
        if text:
            hist = track.get('plate_text_hist', [])
            hist.append(text)
            if len(hist) > self.MAX_HISTORY:
                hist = hist[-self.MAX_HISTORY:] # chỉ giữ lịch sử gần nhất
            track['plate_text_hist'] = hist
            
            # Lấy biển xuất hiện nhiều nhất (ổn định nhất)
            best = max(set(hist), key=hist.count)
            if hist.count(best) >= self.STABLE_THRESHOLD:
                track['plate_stable_text'] = best


                # =========================================
                # 9️⃣ LƯU ẢNH BIỂN SỐ (CHỐNG TRÙNG)
                # =========================================
                if best and len(best) >= 6 and 'plate_bbox' in track:
                    save_dir = "output/plates"
                    os.makedirs(save_dir, exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    frame_id = track.get('frame_number', 0)
                    fname = f"{timestamp}_{best}_frame{frame_id}.png"

                    pbx1, pby1, pbx2, pby2 = map(int, track['plate_bbox'])
                    # Giới hạn toạ độ tránh lỗi tràn khung hình
                    h, w = frame.shape[:2]
                    pbx1, pby1 = max(0, pbx1), max(0, pby1)
                    pbx2, pby2 = min(w - 1, pbx2), min(h - 1, pby2)

                    plate_crop = frame[pby1:pby2, pbx1:pbx2]

                    if plate_crop.size > 0:
                        # --- Kiểm tra vị trí di chuyển của biển so với lần lưu trước ---
                        current_center = (
                            int((pbx1 + pbx2) / 2),
                            int((pby1 + pby2) / 2)
                        )

                        last_center = track.get("last_plate_center")
                        if last_center is not None:
                            move_dist = np.hypot(current_center[0] - last_center[0],
                                                current_center[1] - last_center[1])
                            # Chỉ lưu nếu di chuyển hơn 50px
                            if move_dist < 30:
                                return track.get('plate_bbox'), track.get('plate_stable_text', "")
                        # Cập nhật vị trí lần cuối
                        track["last_plate_center"] = current_center

                        # --- Lưu ảnh ---
                        save_path = os.path.join(save_dir, fname)
                        cv2.imwrite(save_path, plate_crop)
                        print(f"📸 Saved plate image: {save_path}")

        # =========================================
        # 🔚 TRẢ KẾT QUẢ RA NGOÀI
        # =========================================
        return track.get('plate_bbox'), track.get('plate_stable_text', "")

    
    #Phát hiện các hành vi vi phạm:
    def check_violations(self, tracked_vehicles, frame_number, frame=None):
        """Check for various traffic violations"""
        violations = []

        for track_id, vehicle in tracked_vehicles.items():
            bbox = vehicle['bbox']
            class_name = vehicle['class_name']

            # ✅ Khởi tạo track_state đúng chỗ
            track_state = self.vehicle_tracks.get(track_id, {})
            # sau khi xử lý xong track_state
            self.vehicle_tracks[track_id] = track_state
           
            # ==============================
            # 🪖 Kiểm tra vi phạm mũ bảo hiểm
            # ==============================
            from collections import deque
            should_check_helmet = False

            if class_name == 'motorcycle':
                should_check_helmet = True
            elif class_name == 'car':
                # có thể là xe máy bị phân loại sai
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                aspect_ratio = width / height if height > 0 else 0

                is_small_vehicle = width < 150 and height < 150
                is_motorcycle_like = 0.8 < aspect_ratio < 2.0 and width < 200 and height < 200

                if is_small_vehicle or is_motorcycle_like:
                    should_check_helmet = True
                    #print(f"Detected potential motorcycle misclassified as car: ID {track_id}, size: {width}x{height}, ratio: {aspect_ratio:.2f}")

            if should_check_helmet and frame is not None:
                if track_id not in self.helmet_state:
                    self.helmet_state[track_id] = deque(maxlen=self.config.HELMET_BUFFER_SIZE)

                try:
                    no_helmet = self.detect_helmets(frame, bbox)
                    self.helmet_state[track_id].append(no_helmet)

                    required_true_count = 15
                    if self.helmet_state[track_id].count(True) >= required_true_count:
                        already_reported = any(
                            v['track_id'] == track_id and v['type'] == 'NO_HELMET'
                            for v in self.violation_history
                        )
                        if not already_reported:
                            violations.append({
                                'type': 'NO_HELMET',
                                'description': self.config.VIOLATION_TYPES['NO_HELMET'],
                                'track_id': track_id,
                                'bbox': bbox,
                                'frame': frame_number,
                                'timestamp': time.time()
                            })
                except Exception as e:
                    print(f"Helmet detection error: {e}")


        return violations
    
    def process_frame(self, frame, frame_number):
        """Process a single frame for traffic violations"""
        
        # Detect vehicles
        vehicles = self.detect_vehicles(frame)
        
        # Track vehicles
        tracked_vehicles = self.track_vehicles(vehicles, frame)
        
        # plate recognition per tracked vehicle
        for tid, v in tracked_vehicles.items():
            cls = v.get('class_name', '')
            if cls in ['car', 'motorcycle', 'bus', 'truck']:
                bbox = v.get('bbox')
                if bbox:
                    plate_bbox, stable_text = self.update_plate_tracks(tid, bbox, frame)
                    if stable_text:
                        v['plate_text'] = stable_text
                        # also store into vehicle_tracks
                        if tid in self.vehicle_tracks:
                            self.vehicle_tracks[tid]['plate_stable_text'] = stable_text
        
        # Check for violations
        violations = self.check_violations(tracked_vehicles, frame_number, frame)
        
        # Add to violation history
        for violation in violations:
            self.violation_history.append(violation)
        
        return tracked_vehicles, violations
    
    def draw_annotations(self, frame, tracked_vehicles, violations):
        """Vẽ khung và thông tin phương tiện + biển số lên frame"""
        annotated_frame = frame.copy()

        for track_id, vehicle in tracked_vehicles.items():
            bbox = vehicle['bbox']
            class_name = vehicle.get('class_name', 'vehicle')
            confidence = vehicle.get('confidence', 0.0)
            x1, y1, x2, y2 = bbox

            # --- Màu khung: đỏ nếu vi phạm, xanh nếu bình thường ---
            has_violation = any(v['track_id'] == track_id for v in violations)
            color = (0, 0, 255) if has_violation else (0, 255, 0)

            # --- Vẽ khung quanh xe ---
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # --- Biển số (nếu có) ---
            plate_text = vehicle.get('plate_text') or (
                self.vehicle_tracks.get(track_id, {}).get('plate_stable_text', "")
                if track_id in self.vehicle_tracks else ""
            )

            # --- Lấy bbox biển số nếu có ---
            plate_bbox = self.vehicle_tracks.get(track_id, {}).get('plate_bbox', None)
            if plate_bbox:
                px1, py1, px2, py2 = map(int, plate_bbox)
                # Vẽ khung biển số bằng màu vàng
                cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (0, 255, 255), 2)
                # Ghi chữ "Plate" phía trên
                cv2.putText(annotated_frame, "BKS", (px1, py1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # --- Hàng 1: ID + loại xe + độ tin cậy ---
            speed = self.vehicle_tracks.get(track_id, {}).get('speed', 0)
            label_top = f"ID:{track_id} {class_name} {confidence:.2f} " #| {speed:.1f} km/h
            cv2.putText(annotated_frame, label_top, (x1, y1 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # --- Hàng 2: Biển số ---
            if plate_text:
                cv2.putText(annotated_frame, f"Plate: {plate_text}",
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # --- Hiển thị vi phạm ---
        # y_offset = 30
        # for violation in violations:
        #     text = f"⚠ {violation['description']}"
        #     cv2.putText(annotated_frame, text, (10, y_offset),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        #     y_offset += 30

        # --- Hiển thị trạng thái đèn giao thông ---
        # traffic_text = f"Traffic Light: {self.traffic_light_state.upper()}"
        # cv2.putText(annotated_frame, traffic_text,
        #             (10, annotated_frame.shape[0] - 30),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        #             self.config.TRAFFIC_LIGHT_COLORS.get(self.traffic_light_state, (255, 255, 255)), 2)

        return annotated_frame


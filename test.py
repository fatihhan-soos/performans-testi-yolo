import cv2
import torch
import time
import pandas as pd
import numpy as np
from ultralytics import YOLO
from datetime import datetime

# 🔹 Letterbox fonksiyonu
def letterbox(im, new_shape, color=(114, 114, 114), auto=False, scaleup=True, stride=32):
    """YOLO letterbox: resmi istenen boyuta orantılı küçültür ve kenarları doldurur."""
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Ölçek faktörü
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # büyütmeyi engelle
        r = min(r, 1.0)

    # Yeni pad'siz boyut
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))

    # Padding hesapla
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)

    dw /= 2
    dh /= 2

    # Yeniden boyutlandırma
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im


# 🔹 Ayarlar
video_path = "indir.mp4"
model_path = "yolo11n.pt"
imgsz = (416, 640)
device = "cuda"
log_file = "run_summary.csv"
detection_log = "detection_details.csv"

# letterbox opsiyonları
auto = False
scaleup = True
stride = 32

# 🔹 Model yükle
model = YOLO(model_path).to(device)
model.eval()
torch.set_grad_enabled(False)

# 🔹 Video kaynağını aç
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"❌ Video açılamadı: {video_path}")
    exit()

# 🔹 Başlangıç zamanı
start_time = time.time()
start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(f"▶️ Test başladı: {start_str}")
print(f"Model: {model_path} | Cihaz: {device} | Çözünürlük: {imgsz}")

frame_count = 0
frame_times = []
detections = []  # frame bazlı tespit kaydı için

# 🔹 Kareleri işle
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = letterbox(frame, new_shape=imgsz, auto=auto, scaleup=scaleup, stride=stride)

    frame_tensor = (
        torch.from_numpy(frame)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .float()
        .div_(255.0)
        .to(device, non_blocking=True)
    )

    t0 = time.time()
    with torch.no_grad():
        results = model(frame_tensor, verbose=False)
    torch.cuda.synchronize()
    t1 = time.time()

    frame_times.append((t1 - t0) * 1000)
    frame_count += 1

    # 🔸 Tespit detaylarını kaydet
    boxes = results[0].boxes
    names = model.names
    for i in range(len(boxes)):
        cls = int(boxes.cls[i])
        conf = float(boxes.conf[i])
        x1, y1, x2, y2 = map(float, boxes.xyxy[i])
        detections.append({
            "frame": frame_count,
            "class_id": cls,
            "class_name": names[cls],
            "confidence": round(conf, 4),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1)
        })

    if cv2.waitKey(1) & 0xFF == 27:
        break

# 🔹 Temizlik
cap.release()
cv2.destroyAllWindows()

# 🔹 Süre ve istatistikler
elapsed = time.time() - start_time
avg_fps = frame_count / elapsed if elapsed > 0 else 0
avg_ms_per_frame = sum(frame_times) / len(frame_times) if frame_times else 0

# 🔹 Özet log (toplu test için)
summary = pd.DataFrame([{
    "timestamp": start_str,
    "model": model_path,
    "video": video_path,
    "device": device,
    "resolution": f"{imgsz[0]}x{imgsz[1]}",
    "total_frames": frame_count,
    "elapsed_sec": round(elapsed, 2),
    "avg_fps": round(avg_fps, 2),
    "avg_ms_per_frame": round(avg_ms_per_frame, 2),
    "auto": auto,
    "scaleup": scaleup,
    "stride": stride
}])

# 🔹 CSV’ye ekle (önceki loglar korunur)
try:
    existing = pd.read_csv(log_file)
    summary = pd.concat([existing, summary], ignore_index=True)
except FileNotFoundError:
    pass

summary.to_csv(log_file, index=False)

# 🔹 Tespit detaylarını kaydet
pd.DataFrame(detections).to_csv(detection_log, index=False)

# 🔹 Konsol çıktısı
print("\n✅ Test tamamlandı!")
print(f"Toplam kare: {frame_count}")
print(f"Toplam süre: {elapsed:.2f} sn")
print(f"Ortalama FPS: {avg_fps:.2f}")
print(f"Ortalama ms/frame: {avg_ms_per_frame:.2f}")
print(f"📊 Özet log kaydedildi: {log_file}")
print(f"🧾 Tespit detayları kaydedildi: {detection_log}")

# test_model.py

from ultralytics import YOLO
import cv2
import os

# 1. Eğitilmiş modelimizin yolunu belirtiyoruz
MODEL_PATH = 'models/HavaHedefleri_YOLOv8n_v4/weights/best.pt'

# 2. Test etmek istediğimiz görselin yolunu belirtiyoruz
#    Bu yolu kendi kaydettiğiniz görselin adıyla güncelleyin.
IMAGE_PATH = 'test_assets/test_image.jpg'

# 3. Sonuçların kaydedileceği klasörü belirleyelim
OUTPUT_DIR = 'test_results'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 4. Modeli yükle
try:
    model = YOLO(MODEL_PATH)
    print(f"Model başarıyla yüklendi: {MODEL_PATH}")
except Exception as e:
    print(f"Hata: Model yüklenemedi. Yolun doğru olduğundan emin olun. Hata mesajı: {e}")
    exit()

# 5. Görsel üzerinde tahmin (inference) yap
print(f"'{IMAGE_PATH}' üzerinde tahmin yapılıyor...")
results = model(IMAGE_PATH)

# 6. Sonuçları işle ve kaydet
#    results listesindeki her bir sonuç bir görüntüye aittir. Biz tek görüntü işledik.
for i, r in enumerate(results):
    # Tespit edilen nesnelerin kutularını, etiketlerini ve güven skorlarını yazdır
    print(f"--- Görüntü {i+1} için tespit edilen nesneler ---")
    for box in r.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        print(f"Nesne: {class_name}, Güven Skoru: {confidence:.2f}")

    # Sonuçları çizdirilmiş görüntüyü kaydet
    output_filename = os.path.join(OUTPUT_DIR, os.path.basename(IMAGE_PATH))
    annotated_image = r.plot() # Bounding box'ları ve etiketleri çizer
    cv2.imwrite(output_filename, annotated_image)
    
    print(f"\nSonuçlar başarıyla '{output_filename}' dosyasına kaydedildi.")
    
    # İsterseniz sonucu bir pencerede de gösterebilirsiniz
    cv2.imshow("Tespit Sonucu", annotated_image)
    print("Sonucu kapatmak için herhangi bir tuşa basın...")
    cv2.waitKey(0) # Bir tuşa basılana kadar bekle
    cv2.destroyAllWindows()
from ultralytics import YOLO
from src.preprocessing.radar_preprocessor import RadarPreprocessor
from src.fusion.data_fusion import SensorFusion
import cv2
import os
import matplotlib.pyplot as plt
import numpy as np

# --- AYARLAR ---
# Eğitim bittiği için son modelinizi buraya yazın (v32 klasörüydü sanırım)
MODEL_PATH = r'models/HavaHedefleri_YOLOv8n_v4/weights/best.pt' 
IMAGE_PATH = 'test_assets/test_image.jpg'
RADAR_FILE = 'data/radar/sample_radar.csv'

def draw_radar_scope(radar_data, fused_id=None):
    """
    Radar verilerini 2D Polar (Yuvarlak) grafikte çizer.
    Eşleşen (Fused) hedefi Kırmızı, diğerlerini Mavi gösterir.
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    # Ayarlar
    ax.set_theta_zero_location("N") # 0 Derece Kuzey (Yukarı) olsun
    ax.set_theta_direction(-1)      # Saat yönünde artsın
    ax.set_rlabel_position(90)      # Mesafe etiketleri sağda dursun
    ax.set_title("HAVA SAVUNMA RADAR EKRANI (PPI SCOPE)", va='bottom', fontweight='bold')
    
    # Görüş Alanı (FOV) Çizgileri (Kamera açısı +/- 30 derece)
    ax.fill_between(np.radians(np.linspace(-30, 30, 100)), 0, 15000, color='yellow', alpha=0.1, label='Kamera Görüş Alanı')

    # Hedefleri Çiz
    for index, target in radar_data.iterrows():
        r = target['range']
        theta = np.radians(target['azimuth'])
        tid = int(target['target_id'])
        
        if tid == fused_id:
            # Eşleşen Hedef (FÜZYON) -> KIRMIZI VE BÜYÜK
            ax.scatter(theta, r, c='red', s=200, marker='^', label='Füzyon Hedefi (Onaylı)', zorder=10)
            ax.text(theta, r + 500, f"ID:{tid}\n(Onaylı)", color='red', fontweight='bold', ha='center')
        else:
            # Diğer Hedefler -> MAVİ
            ax.scatter(theta, r, c='blue', s=100, marker='o', alpha=0.6)
            ax.text(theta, r + 500, f"ID:{tid}", color='blue', fontsize=8, ha='center')

    ax.legend(loc='lower left')
    
    # Grafiği Kaydet
    output_path = "test_results/radar_scope.png"
    plt.savefig(output_path)
    print(f"[INFO] Radar ekran görüntüsü kaydedildi: {output_path}")
    # Grafiği Ekrana Bas (Pencere açılır)
    plt.show()

def main():
    print("\n" + "="*60)
    print("       GELİŞMİŞ FÜZYON VE GÖRSELLEŞTİRME SİSTEMİ")
    print("="*60)

    # 1. RADAR OKUMA
    print("\n[1] Radar Taraması...")
    try:
        radar_prep = RadarPreprocessor(RADAR_FILE)
        radar_data = radar_prep.process_data()
        print(f"    -> {len(radar_data)} iz tespit edildi.")
    except Exception as e:
        print(f"    -> HATA: {e}")
        return

    # 2. GÖRÜNTÜ İŞLEME
    print("\n[2] Görüntü İşleme (YOLOv8)...")
    if not os.path.exists(MODEL_PATH):
        print(f"    -> UYARI: Model bulunamadı ({MODEL_PATH}). last.pt deneniyor...")
        # Burayı kendi yolunuza göre ayarlayın
        
    try:
        model = YOLO(MODEL_PATH)
        results = model(IMAGE_PATH, verbose=False)
    except:
        print("    -> Model yüklenemedi, demo modunda devam ediliyor...")
        results = []

    yolo_detections = []
    if len(results) > 0:
        img_width = results[0].orig_shape[1]
        for r in results:
            for box in r.boxes:
                cls_name = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                center_x = (box.xyxy[0][0] + box.xyxy[0][2]) / 2 / img_width
                
                yolo_detections.append({
                    'class': cls_name, 'conf': conf, 'center_x': float(center_x)
                })
                print(f"    -> Tespit: {cls_name} (%{conf*100:.1f})")

    # 3. FÜZYON
    print("\n[3] Sensör Füzyonu Hesaplanıyor...")
    fusion_engine = SensorFusion()
    final_results = fusion_engine.match_targets(yolo_detections, radar_data)

    fused_target_id = None # Görselleştirme için ID'yi tutacağız

    print("\n" + "-"*60)
    print(f"{'DURUM':<15} {'SINIF':<12} {'MESAFE':<10} {'HIZ':<10} {'ID':<5}")
    print("-" * 60)
    
    for obj in final_results:
        print(f"{obj['Durum']:<15} {obj['Sınıf']:<12} {obj['Mesafe']:<10} {obj['Hız']:<10} {obj['Fusion_ID']}")
        if obj['Durum'] == "EŞLEŞTİ (FUSED)":
            fused_target_id = obj['Fusion_ID']
            
    print("-" * 60 + "\n")

    # 4. RADAR GÖRSELLEŞTİRME (YENİ ÖZELLİK)
    print("[4] Radar Ekranı Çiziliyor...")
    draw_radar_scope(radar_data, fused_target_id)

if __name__ == "__main__":
    main()
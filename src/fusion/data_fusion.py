import pandas as pd
import numpy as np

class SensorFusion:
    def __init__(self):
        # Kameranın yatay görüş açısı (Field of View - FOV)
        # Genellikle standart kameralar 60-90 derece arasındadır.
        self.camera_fov = 60.0 

    def match_targets(self, yolo_detections, radar_tracks):
        """
        YOLO tespitleri ile Radar izlerini 'Açısal Fark'a göre eşleştirir.
        
        Args:
            yolo_detections: Liste (class_name, confidence, bbox_center_x_ratio)
                             bbox_center_x_ratio: 0.0 (sol) ile 1.0 (sağ) arası değer
            radar_tracks: Pandas DataFrame (radar verileri)
        
        Returns:
            fused_objects: Birleştirilmiş nesne listesi
        """
        fused_objects = []
        
        # Radar verisi boşsa veya YOLO tespiti yoksa işlemi durdur
        if len(yolo_detections) == 0:
            return []

        # Her bir YOLO tespiti için en uygun radar hedefini bul
        for detection in yolo_detections:
            cls_name = detection['class']
            conf = detection['conf']
            center_x = detection['center_x'] # 0.0 ile 1.0 arası

            # --- MATEMATİKSEL DÖNÜŞÜM ---
            # Görüntüdeki piksel konumunu (0-1 arası) Dereceye (-30 ile +30) çeviriyoruz.
            # 0.0 (sol)  -> -30 derece
            # 0.5 (orta) -> 0 derece
            # 1.0 (sağ)  -> +30 derece
            visual_angle = (center_x - 0.5) * self.camera_fov

            best_match = None
            min_angle_diff = 15.0 # Eşik Değer: Maksimum 15 derece hata payı kabul et

            # Mevcut radar izleri içinde döngü
            if radar_tracks is not None and not radar_tracks.empty:
                for index, track in radar_tracks.iterrows():
                    radar_angle = track['azimuth']
                    
                    # Mutlak açı farkını hesapla
                    diff = abs(visual_angle - radar_angle)
                    
                    if diff < min_angle_diff:
                        min_angle_diff = diff
                        best_match = track

            # --- EŞLEŞTİRME SONUCU ---
            if best_match is not None:
                # EŞLEŞME BAŞARILI (FÜZYON)
                obj = {
                    "Durum": "EŞLEŞTİ (FUSED)",
                    "Fusion_ID": int(best_match['target_id']),
                    "Sınıf": cls_name,
                    "Güven": f"%{conf*100:.1f}",
                    "Mesafe": f"{best_match['range']}m",
                    "Hız": f"{best_match['velocity']} m/s",
                    "Açı_Kamera": f"{visual_angle:.1f}°",
                    "Açı_Radar": f"{best_match['azimuth']:.1f}°"
                }
                fused_objects.append(obj)
            else:
                # EŞLEŞME YOK (Sadece Görüntü)
                obj = {
                    "Durum": "Sadece Kamera",
                    "Fusion_ID": "N/A",
                    "Sınıf": cls_name,
                    "Güven": f"%{conf*100:.1f}",
                    "Mesafe": "Bilinmiyor",
                    "Hız": "Bilinmiyor",
                    "Açı_Kamera": f"{visual_angle:.1f}°",
                    "Açı_Radar": "Yok"
                }
                fused_objects.append(obj)
        
        return fused_objects
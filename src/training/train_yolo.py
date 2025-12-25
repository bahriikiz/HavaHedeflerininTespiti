# src/training/train_yolo.py

from ultralytics import YOLO
import torch

def main():
    """
    YOLOv8 modelini özel veri setimizle eğitmek için ana fonksiyon.
    """
    # Cihazı kontrol et (Eğer makinede CUDA destekli bir GPU varsa onu kullanır)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Eğitim için kullanılacak cihaz: {device}")

    # YOLOv8'in önceden eğitilmiş (pre-trained) modellerinden birini yüklüyoruz.
    # 'n' (nano) en hızlı ve en hafif olanıdır. Hızlı bir başlangıç için idealdir.
    model = YOLO('yolov8n.pt')

    # Model eğitimi
    # data: Veri setimizin yol haritası olan data.yaml dosyasının yolu.
    # epochs: Modelin tüm veri setini baştan sona kaç kez göreceği (eğitim turu).
    # imgsz: Görüntülerin hangi boyutta işleneceği.
    # project: Eğitim sonuçlarının kaydedileceği ana klasör.
    # name: Bu eğitime özel deney adı. Sonuçlar 'project/name' klasörüne kaydedilir.
    print("Model eğitimi başlıyor...")
    results = model.train(
        data='data/HavaHedefleri-Dataset/data.yaml',
        epochs=100,
        imgsz=640,
        device=device,
        project='models',
        name='HavaHedefleri_YOLOv8n_v5',
        save_period=50    # Her 50 epoch'ta bir modeli yedekle!
    )

    print("Eğitim başarıyla tamamlandı!")
    print(f"Model sonuçları '{results.save_dir}' klasörüne kaydedildi.")
    print(f"En iyi model ağırlıkları: '{results.save_dir}/weights/best.pt'")

if __name__ == '__main__':
    main()
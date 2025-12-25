import pandas as pd
import numpy as np
import os

class RadarPreprocessor:
    def __init__(self, data_path):
        self.data_path = data_path

    def load_data(self):
        """Radar verisini CSV'den yükler."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Radar veri dosyası bulunamadı: {self.data_path}")
        return pd.read_csv(self.data_path)

    def process_data(self):
        """
        Radar verisini okur ve ön işlemden geçirir.
        Polar koordinatları (Mesafe/Açı) -> Kartezyen koordinatlara (X/Y) çevirir.
        """
        df = self.load_data()
        
        # Gürültü temizleme simülasyonu (Örn: Mesafesi 0 olan hatalı verileri at)
        df = df[df['range'] > 0]

        # Koordinat Dönüşümü (Polar -> Cartesian)
        # Radar verisi genellikle (r, theta) formatındadır. Bunu (x, y) yaparız.
        # x = r * cos(theta), y = r * sin(theta)
        # Açıyı radyana çevirmemiz gerekir.
        
        # Not: Radar koordinat sisteminde genellikle Y ekseni ileri yönüdür.
        # X ekseni sağ-sol yönüdür.
        df['x_pos'] = df['range'] * np.sin(np.radians(df['azimuth']))
        df['y_pos'] = df['range'] * np.cos(np.radians(df['azimuth']))
        
        return df

if __name__ == "__main__":
    # Test bloğu
    processor = RadarPreprocessor('data/radar/sample_radar.csv')
    processed_data = processor.process_data()
    print("İşlenmiş Radar Verisi:")
    print(processed_data.head())
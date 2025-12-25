import os
import glob

# --- AYARLAR ---
# 1. Düzeltilecek Klasörün Yolu (Verdiğin Helikopter Train Yolu)
TARGET_FOLDER = r'C:\Users\HFTTF_Mekanik\Desktop\GECICI_IHA\valid\labels'

# 2. Hedef Sınıf ID'si (Helikopter = 2)
NEW_CLASS_ID = 3

def convert_labels():
    # Klasördeki tüm .txt dosyalarını bul
    files = glob.glob(os.path.join(TARGET_FOLDER, "*.txt"))
    
    if len(files) == 0:
        print(f"HATA: Bu klasörde hiç .txt dosyası bulunamadı!\nKontrol et: {TARGET_FOLDER}")
        return

    print(f"Klasör: {TARGET_FOLDER}")
    print(f"Toplam {len(files)} dosya taranıyor... Hedef ID: {NEW_CLASS_ID} yapılıyor.")

    count = 0
    for file_path in files:
        # Dosyayı oku
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        file_changed = False
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) > 0:
                # Mevcut ID ne olursa olsun (0 veya 1), onu 2 yapıyoruz
                if parts[0] != str(NEW_CLASS_ID):
                    parts[0] = str(NEW_CLASS_ID)
                    file_changed = True
                new_lines.append(" ".join(parts))
        
        # Sadece değişiklik varsa kaydet
        if file_changed:
            with open(file_path, 'w') as f:
                f.write("\n".join(new_lines))
            count += 1

    print(f"✅ İşlem Tamamlandı! {count} dosyanın etiketi '3' (İHA) olarak düzeltildi.")

if __name__ == "__main__":
    convert_labels()
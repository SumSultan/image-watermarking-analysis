from pathlib import Path
from urllib.request import urlretrieve
from PIL import Image

# Görüntülerin kaydedileceği klasör
data_dir = Path("data/kodak24")
data_dir.mkdir(parents=True, exist_ok=True)

# Kodak24 veri setinin kaynak adresi
base_url = "https://r0k.us/graphics/kodak/kodak/"

# İlk 20 görüntüyü indir
for i in range(1, 21):
    filename = f"kodim{i:02d}.png"
    url = base_url + filename
    filepath = data_dir / filename

    try:
        print(f"İndiriliyor: {filename}")

        urlretrieve(url, filepath)

        # Görüntünün boyutunu ve bütünlüğünü kontrol et
        with Image.open(filepath) as img:
            print(f"Boyut: {img.size} | Renk: {img.mode}")
            img.verify()

    except Exception as e:
        print(f"Hata: {filename} - {e}")

print("İndirme işlemi sona erdi.")
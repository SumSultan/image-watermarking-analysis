import numpy as np
import io

from PIL import Image


# =====================================================
# 1. JPEG SIKIŞTIRMA SALDIRISI
# =====================================================

def jpeg_attack(image, quality=50):

    # NumPy dizisini PIL görüntüsüne dönüştürme
    pil_image = Image.fromarray(image)

    # Bellekte geçici dosya oluşturma
    buffer = io.BytesIO()

    # JPEG formatında sıkıştırma
    pil_image.save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=2
    )

    # Bellekteki dosyanın başlangıcına dönme
    buffer.seek(0)

    # Sıkıştırılmış görüntüyü yeniden okuma
    with Image.open(buffer) as compressed_image:
        result = np.array(
            compressed_image.convert("RGB")
        )

    buffer.close()

    return result


# =====================================================
# 2. KIRPMA SALDIRISI
# =====================================================

def crop_attack(image, crop_ratio=0.25):

    # NumPy dizisini PIL görüntüsüne dönüştürme
    pil_image = Image.fromarray(image)

    # Orijinal görüntü boyutlarını alma
    width, height = pil_image.size

    # Korunacak alan oranını hesaplama
    remaining_ratio = 1 - crop_ratio

    # En-boy oranını koruyarak yeni boyutları hesaplama
    scale = np.sqrt(remaining_ratio)

    new_width = round(width * scale)
    new_height = round(height * scale)

    # Merkezden kırpma koordinatlarını belirleme
    left = (width - new_width) // 2
    top = (height - new_height) // 2

    right = left + new_width
    bottom = top + new_height

    # Görüntüyü kırpma
    cropped_image = pil_image.crop(
        (left, top, right, bottom)
    )

    # Orijinal boyutlara geri getirme
    resized_image = cropped_image.resize(
        (width, height),
        Image.Resampling.BICUBIC
    )

    return np.array(resized_image)


# =====================================================
# 3. DÖNDÜRME SALDIRISI
# =====================================================

def rotation_attack(image, angle=15):

    # NumPy dizisini PIL görüntüsüne dönüştürme
    pil_image = Image.fromarray(image)

    # Görüntüyü 15 derece döndürme
    rotated_image = pil_image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(0, 0, 0)
    )

    return np.array(rotated_image)


# =====================================================
# 4. TÜM SALDIRILARI UYGULAMA
# =====================================================

def apply_all_attacks(image):

    attacks = {
        "No_Attack": image.copy(),

        "JPEG_Q50": jpeg_attack(
            image,
            quality=50
        ),

        "Crop_25": crop_attack(
            image,
            crop_ratio=0.25
        ),

        "Rotation_15": rotation_attack(
            image,
            angle=15
        )
    }

    return attacks
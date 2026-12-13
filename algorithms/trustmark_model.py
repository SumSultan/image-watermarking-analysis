import numpy as np
import time

from PIL import Image
from pathlib import Path
from trustmark import TrustMark

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


# =====================================================
# 1. DENEY PARAMETRELERİ
# =====================================================

WATERMARK_LENGTH = 100

IMAGE_PATH = "data/kodak24/kodim01.png"

OUTPUT_DIR = Path("results/watermarked/trustmark")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. TRUSTMARK MODELİNİ YÜKLEME
# =====================================================

print("TrustMark modeli yükleniyor...")

tm = TrustMark(
    use_ECC=False,
    model_type="Q",
    device="cpu",
    loadRemover=False
)

if tm.encoder is None or tm.decoder is None:
    raise RuntimeError("TrustMark modeli yüklenemedi.")

print("TrustMark modeli başarıyla yüklendi.")


# =====================================================
# 3. DAMGA OLUŞTURMA
# =====================================================

def generate_watermark():

    # Diğer algoritmalarla aynı damga
    rng = np.random.default_rng(4201)

    watermark = rng.integers(
        0,
        2,
        size=WATERMARK_LENGTH
    )

    return watermark


# =====================================================
# 4. DAMGA YERLEŞTİRME
# =====================================================

def embed_watermark(image, watermark):

    # NumPy dizisini PIL görüntüsüne dönüştürme
    pil_image = Image.fromarray(image)

    # Bitleri karakter dizisine dönüştürme
    binary_watermark = "".join(
        str(int(bit)) for bit in watermark
    )

    # Damga uzunluğu kontrolü
    if len(binary_watermark) != WATERMARK_LENGTH:
        raise ValueError("Damga 100 bit olmalıdır.")

    # TrustMark encoder ile damga yerleştirme
    watermarked_image = tm.encode(
        pil_image,
        binary_watermark,
        MODE="binary",
        WM_STRENGTH=1.0
    )

    # Görüntüyü NumPy dizisine dönüştürme
    return np.array(
        watermarked_image.convert("RGB"),
        dtype=np.uint8
    )


# =====================================================
# 5. DAMGAYI GERİ ÇIKARMA
# =====================================================

def extract_watermark(watermarked_image):

    # NumPy dizisini PIL görüntüsüne dönüştürme
    pil_image = Image.fromarray(watermarked_image)

    # TrustMark decoder ile damgayı çıkarma
    decoded_bits, detected, version = tm.decode(
        pil_image,
        MODE="binary"
    )

    # Çıkarılan bitlerin uzunluğunu kontrol etme
    if len(decoded_bits) != WATERMARK_LENGTH:
        raise ValueError(
            f"Beklenen 100 bit, alınan {len(decoded_bits)} bit."
        )

    # Karakter dizisini sayısal diziye dönüştürme
    recovered_watermark = np.array(
        [int(bit) for bit in decoded_bits],
        dtype=int
    )

    return recovered_watermark


# =====================================================
# 6. PERFORMANS METRİKLERİNİ HESAPLAMA
# =====================================================

def calculate_metrics(
    original,
    watermarked,
    original_wm,
    recovered_wm
):

    # PSNR
    psnr = peak_signal_noise_ratio(
        original,
        watermarked,
        data_range=255
    )

    # SSIM
    ssim = structural_similarity(
        original,
        watermarked,
        channel_axis=2,
        data_range=255
    )

    # BER
    ber = np.mean(
        original_wm != recovered_wm
    )

    return psnr, ssim, ber


# =====================================================
# 7. ANA PROGRAM
# =====================================================

if __name__ == "__main__":

    # Orijinal görüntüyü okuma
    with Image.open(IMAGE_PATH) as image:

        original_image = np.array(
            image.convert("RGB"),
            dtype=np.uint8
        )

    # Damga oluşturma
    watermark = generate_watermark()

    print("\n--- ORİJİNAL DAMGA ---")
    print(watermark)


    # =================================================
    # 8. DAMGA YERLEŞTİRME
    # =================================================

    start_time = time.perf_counter()

    watermarked_image = embed_watermark(
        original_image,
        watermark
    )

    embedding_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Damgalanmış görüntüyü kaydetme
    output_path = (
        OUTPUT_DIR / "kodim01_watermarked.png"
    )

    Image.fromarray(watermarked_image).save(
        output_path
    )


    # =================================================
    # 9. DAMGAYI GERİ ÇIKARMA
    # =================================================

    with Image.open(output_path) as image:

        saved_image = np.array(
            image.convert("RGB")
        )

    start_time = time.perf_counter()

    recovered_watermark = extract_watermark(
        saved_image
    )

    extraction_time = (
        time.perf_counter() - start_time
    ) * 1000

    print("\n--- GERİ ÇIKARILAN DAMGA ---")
    print(recovered_watermark)


    # =================================================
    # 10. PERFORMANS DEĞERLENDİRMESİ
    # =================================================

    psnr, ssim, ber = calculate_metrics(
        original_image,
        saved_image,
        watermark,
        recovered_watermark
    )

    error_count = np.sum(
        watermark != recovered_watermark
    )


    # =================================================
    # 11. SONUÇLARI EKRANA YAZDIRMA
    # =================================================

    print("\n--- TRUSTMARK DENEY SONUÇLARI ---")

    print(f"Görüntü: {IMAGE_PATH}")

    print(f"Model: TrustMark-Q")

    print(f"Damga kapasitesi: {tm.schemaCapacity()} bit")

    print(f"Damga uzunluğu: {WATERMARK_LENGTH} bit")

    print(f"PSNR: {psnr:.4f} dB")

    print(f"SSIM: {ssim:.6f}")

    print(f"BER: {ber:.6f}")

    print(f"Hatalı bit sayısı: {error_count}")

    print(f"Doğru bit oranı: %{(1 - ber) * 100:.2f}")

    print(
        f"Damga yerleştirme süresi: "
        f"{embedding_time:.4f} ms"
    )

    print(
        f"Damga çıkarma süresi: "
        f"{extraction_time:.4f} ms"
    )

    print(
        f"Toplam süre: "
        f"{embedding_time + extraction_time:.4f} ms"
    )

    print(f"\nKaydedilen görüntü: {output_path}")

    if ber == 0:

        print("\nDamga hatasız geri çıkarıldı.")

    else:

        print("\nDamga çıkarılırken bit hatası oluştu.")
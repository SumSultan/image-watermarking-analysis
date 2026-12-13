import numpy as np
import pywt
import time

from PIL import Image
from pathlib import Path
from scipy.fft import dctn, idctn
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


# =====================================================
# 1. DENEY PARAMETRELERİ
# =====================================================

BLOCK_SIZE = 4
WATERMARK_LENGTH = 100
STRENGTH = 36

IMAGE_PATH = "data/kodak24/kodim01.png"

OUTPUT_DIR = Path("results/watermarked/dwt_dct_svd")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. DAMGA OLUŞTURMA
# =====================================================

def generate_watermark():

    # İlk algoritma ile aynı damgayı oluşturma
    rng = np.random.default_rng(4201)

    watermark = rng.integers(
        0,
        2,
        size=WATERMARK_LENGTH
    )

    return watermark


# =====================================================
# 3. PARLAKLIK BİLEŞENİNİ HESAPLAMA
# =====================================================

def get_luminance(image):

    Y = (
        0.299 * image[:, :, 0]
        + 0.587 * image[:, :, 1]
        + 0.114 * image[:, :, 2]
    )

    return Y


# =====================================================
# 4. LL BANDINI BLOKLARA AYIRMA
# =====================================================

def split_blocks(LL):

    height, width = LL.shape

    blocks = LL.reshape(
        height // BLOCK_SIZE,
        BLOCK_SIZE,
        width // BLOCK_SIZE,
        BLOCK_SIZE
    )

    blocks = blocks.transpose(0, 2, 1, 3)

    blocks = blocks.reshape(
        -1,
        BLOCK_SIZE,
        BLOCK_SIZE
    )

    return blocks


# =====================================================
# 5. BLOKLARI TEKRAR BİRLEŞTİRME
# =====================================================

def merge_blocks(blocks, height, width):

    blocks = blocks.reshape(
        height // BLOCK_SIZE,
        width // BLOCK_SIZE,
        BLOCK_SIZE,
        BLOCK_SIZE
    )

    blocks = blocks.transpose(0, 2, 1, 3)

    return blocks.reshape(height, width)


# =====================================================
# 6. DWT-DCT-SVD DAMGA YERLEŞTİRME
# =====================================================

def embed_watermark(image, watermark):

    # Parlaklık bileşenini elde etme
    Y = get_luminance(image)

    # DWT dönüşümü
    LL, (LH, HL, HH) = pywt.dwt2(Y, "haar")

    height, width = LL.shape

    # LL bandını 4x4 bloklara ayırma
    blocks = split_blocks(LL)

    # DCT dönüşümü
    dct_blocks = dctn(
        blocks,
        axes=(-2, -1),
        norm="ortho"
    )


    # =================================================
    # SVD AYRIŞIMI
    # =================================================

    U, S, Vh = np.linalg.svd(
        dct_blocks,
        full_matrices=False
    )

    # Damgayı bütün bloklara dağıtma
    repeated_watermark = np.resize(
        watermark,
        len(dct_blocks)
    )

    # En büyük tekil değere damga yerleştirme
    S[:, 0] = STRENGTH * (
        np.floor(S[:, 0] / STRENGTH)
        + 0.25
        + 0.5 * repeated_watermark
    )


    # =================================================
    # MATRİSLERİ YENİDEN OLUŞTURMA
    # =================================================

    modified_dct_blocks = (
        U * S[:, np.newaxis, :]
    ) @ Vh

    # Ters DCT dönüşümü
    modified_blocks = idctn(
        modified_dct_blocks,
        axes=(-2, -1),
        norm="ortho"
    )

    # Blokları tekrar birleştirme
    modified_LL = merge_blocks(
        modified_blocks,
        height,
        width
    )

    # Ters DWT dönüşümü
    modified_Y = pywt.idwt2(
        (modified_LL, (LH, HL, HH)),
        "haar"
    )

    # Parlaklık farkını hesaplama
    difference = modified_Y - Y

    # Değişimi RGB kanallarına uygulama
    watermarked_image = (
        image + difference[:, :, np.newaxis]
    )

    # Piksel değerlerini sınırlandırma
    watermarked_image = np.clip(
        np.rint(watermarked_image),
        0,
        255
    ).astype(np.uint8)

    return watermarked_image


# =====================================================
# 7. DAMGAYI GERİ ÇIKARMA
# =====================================================

def extract_watermark(watermarked_image):

    # Parlaklık bileşenini hesaplama
    Y = get_luminance(watermarked_image)

    # DWT dönüşümü
    LL, _ = pywt.dwt2(Y, "haar")

    # Bloklara ayırma
    blocks = split_blocks(LL)

    # DCT dönüşümü
    dct_blocks = dctn(
        blocks,
        axes=(-2, -1),
        norm="ortho"
    )

    # SVD ile tekil değerleri hesaplama
    S = np.linalg.svd(
        dct_blocks,
        compute_uv=False
    )

    # En büyük tekil değerleri seçme
    singular_values = S[:, 0]

    # Damga bitlerini geri çıkarma
    extracted_bits = (
        (singular_values % STRENGTH)
        >= STRENGTH / 2
    ).astype(int)

    # Çoğunluk oylaması
    recovered_watermark = np.zeros(
        WATERMARK_LENGTH,
        dtype=int
    )

    for i in range(WATERMARK_LENGTH):

        votes = extracted_bits[i::WATERMARK_LENGTH]

        recovered_watermark[i] = int(
            np.mean(votes) > 0.5
        )

    return recovered_watermark


# =====================================================
# 8. PERFORMANS METRİKLERİNİ HESAPLAMA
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
# 9. ANA PROGRAM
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
    # DAMGA YERLEŞTİRME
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
    # DAMGAYI GERİ ÇIKARMA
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
    # PERFORMANS HESAPLAMA
    # =================================================

    psnr, ssim, ber = calculate_metrics(
        original_image,
        saved_image,
        watermark,
        recovered_watermark
    )

    # Teorik kapasite
    height, width = original_image.shape[:2]

    capacity = (
        (height // 2 // BLOCK_SIZE)
        * (width // 2 // BLOCK_SIZE)
    )

    # Hatalı bit sayısı
    error_count = np.sum(
        watermark != recovered_watermark
    )


    # =================================================
    # SONUÇLARI EKRANA YAZDIRMA
    # =================================================

    print("\n--- DWT-DCT-SVD DENEY SONUÇLARI ---")

    print(f"Görüntü: {IMAGE_PATH}")

    print(f"Teorik kapasite: {capacity} bit")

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

    print(
        f"\nKaydedilen görüntü: {output_path}"
    )

    if ber == 0:

        print("\nDamga hatasız geri çıkarıldı.")

    else:

        print("\nDamga çıkarılırken bit hatası oluştu.")
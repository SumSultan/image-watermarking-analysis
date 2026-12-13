import numpy as np
import time
import csv

from pathlib import Path
from PIL import Image

from algorithms.dwt_dct_svd import (
    embed_watermark,
    extract_watermark,
    calculate_metrics
)

from utils.attacks import apply_all_attacks


# =====================================================
# 1. DENEY PARAMETRELERİ
# =====================================================

IMAGE_COUNT = 20
WATERMARK_LENGTH = 100
SEED = 4200

ALGORITHM_NAME = "DWT-DCT-SVD"


# =====================================================
# 2. DOSYA VE KLASÖR YOLLARI
# =====================================================

DATA_DIR = Path("data/kodak24")

WATERMARKED_DIR = Path("results/watermarked/dwt_dct_svd")

ATTACKED_DIR = Path("results/attacked/dwt_dct_svd")

METRICS_DIR = Path("results/metrics")

WATERMARKED_DIR.mkdir(parents=True, exist_ok=True)
ATTACKED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 3. DAMGA OLUŞTURMA
# =====================================================

def generate_watermark(image_number):

    # Her görüntü için farklı ancak tekrarlanabilir damga
    rng = np.random.default_rng(SEED + image_number)

    watermark = rng.integers(
        0,
        2,
        size=WATERMARK_LENGTH
    )

    return watermark


# =====================================================
# 4. CSV DOSYASINA KAYDETME
# =====================================================

def save_csv(data, file_path):

    with open(
        file_path,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=data[0].keys()
        )

        writer.writeheader()
        writer.writerows(data)


# =====================================================
# 5. ORTALAMA VE STANDART SAPMA HESAPLAMA
# =====================================================

def calculate_summary(results):

    attack_names = [
        "No_Attack",
        "JPEG_Q50",
        "Crop_25",
        "Rotation_15"
    ]

    summary = []

    metrics = [
        "PSNR_dB",
        "SSIM",
        "BER",
        "Bit_Accuracy_Percent",
        "Embedding_Time_ms",
        "Extraction_Time_ms",
        "Total_Time_ms"
    ]

    for attack in attack_names:

        # Aynı saldırıya ait sonuçları seçme
        filtered_results = [
            row for row in results
            if row["Attack"] == attack
        ]

        summary_row = {
            "Algorithm": ALGORITHM_NAME,
            "Attack": attack,
            "Image_Count": len(filtered_results)
        }

        # Her metrik için ortalama ve standart sapma
        for metric in metrics:

            values = [
                row[metric]
                for row in filtered_results
            ]

            summary_row[f"{metric}_Mean"] = round(
                float(np.mean(values)), 6
            )

            summary_row[f"{metric}_Std"] = round(
                float(np.std(values, ddof=1)), 6
            )

        # Damganın hatasız çıkarıldığı görüntü sayısı
        successful_images = sum(
            row["BER"] == 0
            for row in filtered_results
        )

        summary_row["Perfect_Extraction_Count"] = (
            successful_images
        )

        summary.append(summary_row)

    return summary


# =====================================================
# 6. ANA DENEY FONKSİYONU
# =====================================================

def run_experiment():

    results = []

    print("\n======================================")
    print("DWT-DCT-SVD - KODAK24 DENEYLERİ")
    print("======================================")

    print(f"Görüntü sayısı: {IMAGE_COUNT}")
    print(f"Damga uzunluğu: {WATERMARK_LENGTH} bit")
    print("Deney koşulu sayısı: 4")

    # Tüm görüntülerin mevcut olduğunu kontrol etme
    for i in range(1, IMAGE_COUNT + 1):

        path = DATA_DIR / f"kodim{i:02d}.png"

        if not path.exists():
            raise FileNotFoundError(
                f"Görüntü bulunamadı: {path}"
            )

    # İlk çalıştırma etkisini azaltmak için ısınma
    with Image.open(DATA_DIR / "kodim01.png") as img:
        warmup_image = np.array(img.convert("RGB"))

    warmup_wm = generate_watermark(1)

    warmup_result = embed_watermark(
        warmup_image,
        warmup_wm
    )

    extract_watermark(warmup_result)

    experiment_start = time.perf_counter()


    # =================================================
    # 7. 20 GÖRÜNTÜYÜ SIRAYLA İŞLEME
    # =================================================

    for i in range(1, IMAGE_COUNT + 1):

        image_name = f"kodim{i:02d}.png"

        image_path = DATA_DIR / image_name

        print("\n--------------------------------------")

        print(
            f"[{i}/{IMAGE_COUNT}] "
            f"İşleniyor: {image_name}"
        )

        # Görüntüyü okuma
        with Image.open(image_path) as img:

            original_image = np.array(
                img.convert("RGB")
            )

        # Damga oluşturma
        watermark = generate_watermark(i)


        # =============================================
        # 8. DAMGA YERLEŞTİRME
        # =============================================

        start_time = time.perf_counter()

        watermarked_image = embed_watermark(
            original_image,
            watermark
        )

        embedding_time = (
            time.perf_counter() - start_time
        ) * 1000

        # Damgalanmış görüntüyü kaydetme
        watermarked_path = (
            WATERMARKED_DIR /
            f"kodim{i:02d}_watermarked.png"
        )

        Image.fromarray(watermarked_image).save(
            watermarked_path
        )


        # =============================================
        # 9. SALDIRILARI UYGULAMA
        # =============================================

        attacked_images = apply_all_attacks(
            watermarked_image
        )

        for attack_name, attacked_image in attacked_images.items():

            # Saldırı uygulanmış görüntüleri kaydetme
            if attack_name != "No_Attack":

                output_path = (
                    ATTACKED_DIR /
                    f"kodim{i:02d}_{attack_name}.png"
                )

                Image.fromarray(attacked_image).save(
                    output_path
                )


            # =========================================
            # 10. DAMGAYI GERİ ÇIKARMA
            # =========================================

            start_time = time.perf_counter()

            recovered_watermark = extract_watermark(
                attacked_image
            )

            extraction_time = (
                time.perf_counter() - start_time
            ) * 1000


            # =========================================
            # 11. PERFORMANS METRİKLERİ
            # =========================================

            psnr, ssim, ber = calculate_metrics(
                original_image,
                attacked_image,
                watermark,
                recovered_watermark
            )

            error_count = int(
                np.sum(
                    watermark != recovered_watermark
                )
            )

            accuracy = (1 - ber) * 100

            total_time = (
                embedding_time + extraction_time
            )


            # =========================================
            # 12. SONUÇLARI KAYDETME
            # =========================================

            results.append({

                "Algorithm": ALGORITHM_NAME,

                "Image": image_name,

                "Attack": attack_name,

                "Watermark_Bits": WATERMARK_LENGTH,

                "Seed": SEED + i,

                "PSNR_dB": float(psnr),

                "SSIM": float(ssim),

                "BER": float(ber),

                "Error_Bits": error_count,

                "Bit_Accuracy_Percent": float(accuracy),

                "Embedding_Time_ms": embedding_time,

                "Extraction_Time_ms": extraction_time,

                "Total_Time_ms": total_time

            })

            print(
                f"{attack_name:<15} | "
                f"PSNR: {psnr:.2f} | "
                f"SSIM: {ssim:.4f} | "
                f"BER: {ber:.4f}"
            )


    # =================================================
    # 13. DETAYLI SONUÇLARI KAYDETME
    # =================================================

    detailed_path = (
        METRICS_DIR / "dwt_dct_svd_detailed_results.csv"
    )

    save_csv(results, detailed_path)


    # =================================================
    # 14. ÖZET SONUÇLARI HESAPLAMA
    # =================================================

    summary = calculate_summary(results)

    summary_path = (
        METRICS_DIR / "dwt_dct_svd_summary_results.csv"
    )

    save_csv(summary, summary_path)


    # =================================================
    # 15. ORTALAMA SONUÇLARI EKRANA YAZDIRMA
    # =================================================

    print("\n======================================")
    print("DWT-DCT-SVD ORTALAMA DENEY SONUÇLARI")
    print("======================================")

    for row in summary:

        print(f"\nSaldırı: {row['Attack']}")

        print(
            f"Ortalama PSNR: "
            f"{row['PSNR_dB_Mean']:.4f} dB"
        )

        print(
            f"Ortalama SSIM: "
            f"{row['SSIM_Mean']:.6f}"
        )

        print(
            f"Ortalama BER: "
            f"{row['BER_Mean']:.6f}"
        )

        print(
            f"Ortalama doğru bit oranı: "
            f"%{row['Bit_Accuracy_Percent_Mean']:.2f}"
        )

        print(
            f"Ortalama yerleştirme süresi: "
            f"{row['Embedding_Time_ms_Mean']:.4f} ms"
        )

        print(
            f"Ortalama çıkarma süresi: "
            f"{row['Extraction_Time_ms_Mean']:.4f} ms"
        )

        print(
            f"Ortalama toplam süre: "
            f"{row['Total_Time_ms_Mean']:.4f} ms"
        )

        print(
            f"Hatasız geri çıkarma: "
            f"{row['Perfect_Extraction_Count']}"
            f"/{IMAGE_COUNT}"
        )


    # =================================================
    # 16. DENEYİ TAMAMLAMA
    # =================================================

    experiment_time = (
        time.perf_counter() - experiment_start
    )

    print("\n======================================")
    print("DENEY TAMAMLANDI")
    print("======================================")

    print(f"İşlenen görüntü sayısı: {IMAGE_COUNT}")

    print(f"Toplam deney sonucu: {len(results)}")

    print(
        f"Tüm deneyin çalışma süresi: "
        f"{experiment_time:.2f} saniye"
    )

    print(f"\nDetaylı sonuçlar: {detailed_path}")

    print(f"Özet sonuçlar: {summary_path}")


# =====================================================
# 17. PROGRAMI BAŞLATMA
# =====================================================

if __name__ == "__main__":

    run_experiment()
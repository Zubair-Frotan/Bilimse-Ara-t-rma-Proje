# EuroSAT: Sıfırdan Eğitim ve Transfer Öğrenme

**Konu 10 · VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği (2026–2027 Güz)**
Mohammad Zubair FROTAN · Danışman: Dr. Öğr. Üyesi Samet Kaya

EuroSAT RGB üzerinde, sıfırdan eğitilen küçük bir CNN ile ImageNet-1k ön-eğitimli dört
mimariyi (ResNet-18, ResNet-50, EfficientNet-B0, ViT-S/16) doğrusal sondalama (LP) ve tam
ince ayar (FT) ile; %1–%100 etiket oranlarında, 7 tohumla, veri artırma ablasyonu ve
maliyet ölçümüyle karşılaştırır. Hipotezler ve analiz planı deneylerden önce
sabitlenmiştir (bkz. `docs/`).

## Hızlı başlangıç

**Colab (önerilen):** `notebooks/eurosat_deneyler.ipynb` dosyasını açın, T4 GPU seçin,
hücreleri sırayla çalıştırın. Sonuçlar Google Drive'a yazılır; bağlantı koparsa kaldığı
yerden devam eder.

**Terminal / Jupyter (yerel GPU):**
```bash
pip install -r requirements.txt
python -m src.run_all --phase eda      --data_dir data --results_dir results
python -m src.run_all --phase smoke    --data_dir data --results_dir results
python -m src.run_all --phase tune     --data_dir data --results_dir results
python -m src.run_all --phase main     --data_dir data --results_dir results
python -m src.run_all --phase ablation --data_dir data --results_dir results
python -m src.analysis results
```

## Depo yapısı

| Yol | İçerik |
|---|---|
| `src/config.py` | Deney ızgarasının tek kaynağı (oranlar, tohumlar, öğrenme oranı ızgarası, epoklar) |
| `src/data.py` | İndirme, Neumann/TorchGeo bölmesi, iç içe tabakalı alt kümeler, GPU artırma |
| `src/models.py` | Küçük CNN ve ön-eğitimli modeller, parametre/GFLOP sayımı |
| `src/train.py` | FT/sıfırdan eğitim, LP için özellik çıkarma ve doğrusal başlık |
| `src/run_all.py` | Aşamalar, devam ettirme, sonuç kaydı |
| `src/eda.py` | Keşifsel veri analizi |
| `src/analysis.py` | McNemar + Holm, %95 GA, A12, Friedman/Nemenyi, şekiller, LaTeX tabloları |
| `notebooks/` | Tek başına çalışan Colab/Jupyter defteri (`tools/build_notebook.py` ile üretilir) |
| `tests/` | Analiz hattını sınamak için **sahte** sonuç üreteci (sonuçlar bildiride kullanılmaz) |
| `paper/` | Bildiri (IEEE, LaTeX) |

## Tekrarlanabilirlik

- Bölme: Neumann vd. (2019) 60/20/20 listeleri (16 200 / 5 400 / 5 400); kaynak `results/env.json` ve `subsets.json` içinde.
- Etiket alt kümeleri `results/subsets.json` dosyasına kaydedilir ve her çalıştırmada yeniden üretilip karşılaştırılır.
- Tohum (0–6) alt küme seçimini, başlatmayı, artırmayı ve veri sırasını kontrol eder. GPU üzerindeki cuDNN işlemleri bit düzeyinde deterministik değildir; bu nedenle aynı tohum küçük farklar üretebilir.
- Her koşunun test tahminleri `results/preds/` altında saklanır; tüm tablo ve şekiller `src/analysis.py` ile bu dosyalardan yeniden üretilir.

### Bildirideki sonuçları yeniden üretme (GPU gerekmez)

420 koşunun (315 ana deney + 105 ablasyon) tüm sonuçları, test tahminleri dahil,
depo kökündeki `results.zip` dosyasındadır (dosya sayısı nedeniyle tek arşiv).

```bash
pip install numpy scipy pandas matplotlib
unzip results.zip                              # results/ klasörü oluşur
python -m src.analysis results                 # testler, tablolar, şekiller → results/analysis/
python tools/update_paper.py results           # tablo ve şekilleri paper/generated/ altına kopyalar
python tools/make_numbers.py results           # bildirideki tüm sayılar → paper/generated/numbers.tex
cd paper && latexmk -pdf main.tex              # bildiri
```

## Veri ve lisans

EuroSAT (Helber vd., 2019), MIT lisansı; Copernicus Sentinel-2 verisi içerir. Ayrıntı: `DATA_CARD.md`.

## YZ kullanım beyanı

Planlama, literatür keşfi ve kod iskeleti için üretken YZ (Claude) kullanılmıştır. Tüm
kaynaklar orijinallerinden doğrulanmış, deneyler yazar tarafından koşulmuştur.

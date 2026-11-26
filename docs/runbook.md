# Colab eğitim pilotu

1. [Colab](https://colab.research.google.com/) içinde Dosya → Not defteri yükle ile `notebooks/02_colab_train.ipynb` dosyasını açın. Çalışma zamanı türünden GPU seçin. Başlangıçtaki hesaplama birimi bakiyenizi not edin.
2. Hücreleri yukarıdan aşağıya çalıştırın. İlk hücrede Google Drive bağlantısına izin verin. Dosya seçici açıldığında `data/sft/pilot-v1/train.jsonl` ve `validation.jsonl` dosyalarını birlikte seçin. İçerikleri sabit SHA-256 özetleriyle doğrulanır.
3. Kurulum PyTorch ve CUDA paketlerini, eğitim hücresi sabit model sürümünü indirir. Pilot 20 optimizasyon adımıyla sınırlıdır. Her 10 adımda doğrulama kümesi değerlendirilir. Daha düşük doğrulama kaybına sahip kontrol noktasının adaptörü kaydedilir.
4. Yeniden yükleme hücresi ikinci bir Python işleminde iki kontrol çalıştırır. Başarılı sonuçta `2 passed` görünür. Üretilen cevabı gösterilen referansla karşılaştırın. Bu kontrolün geçmesi metnin finansal doğruluğunu ölçmez.
5. Drive içindeki `BIST-Proje/qwen-pilot-v1/` klasöründe `adapter/`, `training.json` ve `reload.json` dosyalarını kontrol edin. Son hücreye bakiyeleri girerseniz fark `compute_units.json` dosyasına yazılır. Ardından çalışma zamanının bağlantısını kesin ve silin.

Bu sınırlı koşuda gradient accumulation 8, mikro batch 1'dir. Böylece 20 adım yaklaşık bir eğitim turuna karşılık gelir. Sistemin tamamını değerlendirmek için kilitli test ve hocanın araştırma senaryoları ayrı tutulur.

Bir hücre hata verirse hatanın son satırlarını kaydedin. Kesintiden sonra aynı notebook ve Drive hesabıyla aynı dosyaları yükleyin. Eğitim hücresi tamamlanmış kontrol noktasından devam eder. Koşu özeti zaten varsa doğrudan yeniden yükleme kontrolüne geçer. Ana eğitim, yerel GGUF ölçümü ve teslim için model kartı pilot sonuçlarının ardından gelir.

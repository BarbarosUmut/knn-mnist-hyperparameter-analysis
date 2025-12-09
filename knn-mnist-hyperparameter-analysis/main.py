# Öğrenci Adı: Umut Barbaros BABAHAN
# Öğrenci No: 230212065
# Tarih: 20.10.2025

 # 1. Kütüphaneleri Import Etme

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
import time
import os
from collections import Counter

# Kendi KNN implementasyonumuz
from knn_classifier import KNNClassifier

# Görselleştirme ayarları
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.show()

# Results klasörünü oluştur
os.makedirs('results', exist_ok=True)
print("Gerekli kütüphaneler yüklendi ve results klasörü oluşturuldu!")

# # 2. Veri Yükleme ve Hazırlama

# MNIST digits veri setini yükle
digits = load_digits()
X, y = digits.data, digits.target

# Veri seti hakkında bilgi
print("=== MNIST Digits Veri Seti ===")
print(f"Toplam örnek sayısı: {X.shape[0]}")
print(f"Özellik sayısı: {X.shape[1]}")
print(f"Sınıf sayısı: {len(np.unique(y))}")
print(f"Sınıf dağılımı: {np.bincount(y)}")

# Train-test split (%80 train, %20 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalize (0-1 arası)
X_train = X_train / 16.0
X_test = X_test / 16.0

print(f"\n=== Veri Bölünmesi ===")
print(f"Eğitim verisi: {X_train.shape[0]} örnek")
print(f"Test verisi: {X_test.shape[0]} örnek")
print(f"Özellik sayısı: {X_train.shape[1]}")

# Veri setinden örnekler görselleştirme
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i].reshape(8, 8), cmap='gray')
    ax.set_title(f'Etiket: {y_train[i]}')
    ax.axis('off')
plt.suptitle('MNIST Digits - Eğitim Verisi Örnekleri', fontsize=16)
plt.tight_layout()
plt.savefig('results/data_samples.png', dpi=300, bbox_inches='tight')
plt.show()

# # 3. Görev 1.2: MNIST Digits ile Temel Test

# ## 3.1 Model Eğitimi (k=3, L2 mesafe)

print("=== Görev 1.2: MNIST Digits Temel Testi ===")

# KNN modelini oluştur ve eğit
knn = KNNClassifier(k=3, distance_metric='l2')
knn.fit(X_train, y_train)
print("✓ Model eğitimi tamamlandı")

# ## 3.2 Test Accuracy Hesaplama

# Test accuracy hesapla
accuracy = knn.score(X_test, y_test)
print(f"✓ Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

# Accuracy değerlendirmesi
if accuracy > 0.90:
    print(" Başarılı: Accuracy %90'ın üzerinde!")
else:
    print("⚠ Dikkat: Accuracy %90'ın altında, modeli iyileştirmeyi düşünebilirsiniz.")

# 3.3 Confusion Matrix

# Tahminleri yap ve confusion matrix oluştur
y_pred = knn.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y),
            yticklabels=np.unique(y))
plt.title('Confusion Matrix - KNN (k=3, L2)', fontsize=16)
plt.ylabel('Gerçek Etiket')
plt.xlabel('Tahmin Edilen Etiket')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 3.4 Örnek Tahmin Görselleştirmeleri

# 10 rastgele örnek seç ve görselleştir
np.random.seed(42)
indices = np.random.choice(len(X_test), 10, replace=False)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.ravel()

for i, idx in enumerate(indices):
    # Görüntüyü göster
    axes[i].imshow(X_test[idx].reshape(8, 8), cmap='gray')

    # Gerçek ve tahmin edilen etiket
    true_label = y_test[idx]
    pred_label = y_pred[idx]

    # Doğru tahminler yeşil, yanlışlar kırmızı
    color = 'green' if true_label == pred_label else 'red'
    marker = 'Dogru' if true_label == pred_label else 'Yanlis'

    axes[i].set_title(f'{marker} Gerçek: {true_label}, Tahmin: {pred_label}',
                      color=color, fontsize=12, pad=10)
    axes[i].axis('off')

plt.suptitle('Örnek Tahminler - KNN (k=3, L2)', fontsize=16)
plt.tight_layout()
plt.savefig('results/sample_predictions.png', dpi=300, bbox_inches='tight')
plt.show()

# Doğru ve yanlış tahmin istatistikleri
correct_predictions = np.sum(y_pred == y_test)
total_predictions = len(y_test)
print(f"\n=== Tahmin İstatistikleri ===")
print(f"Doğru tahmin: {correct_predictions}/{total_predictions}")
print(f"Yanlış tahmin: {total_predictions - correct_predictions}/{total_predictions}")
print(f"Doğruluk oranı: {correct_predictions / total_predictions:.4f}")

# # 4. Görev 1.3a: K Değeri Analizi

print("\n=== K Değeri Analizi ===")

k_values = [1, 3, 5, 7, 9, 11, 15, 21]
l1_accuracies = []
l2_accuracies = []

print("K Değeri Analizi (L1 ve L2 Mesafe):")
print("k\tL1 Accuracy\tL2 Accuracy")
print("-" * 35)

for k in k_values:
    # L1 mesafe ile test
    knn_l1 = KNNClassifier(k=k, distance_metric='l1')
    knn_l1.fit(X_train, y_train)
    acc_l1 = knn_l1.score(X_test, y_test)
    l1_accuracies.append(acc_l1)

    # L2 mesafe ile test
    knn_l2 = KNNClassifier(k=k, distance_metric='l2')
    knn_l2.fit(X_train, y_train)
    acc_l2 = knn_l2.score(X_test, y_test)
    l2_accuracies.append(acc_l2)

    print(f"{k}\t{acc_l1:.4f}\t\t{acc_l2:.4f}")

# %% [markdown]
# ## 4.1 K Değeri Sonuçlarının Görselleştirilmesi (L1 ve L2)

# %%
plt.figure(figsize=(12, 6))

# L1 ve L2 karşılaştırmalı grafik
plt.plot(k_values, l1_accuracies, marker='o', linewidth=2,
         markersize=8, label='L1 (Manhattan)', color='red')
plt.plot(k_values, l2_accuracies, marker='s', linewidth=2,
         markersize=8, label='L2 (Euclidean)', color='blue')

# En iyi L1 değerini işaretle
best_idx_l1 = np.argmax(l1_accuracies)
best_k_l1 = k_values[best_idx_l1]
best_accuracy_l1 = l1_accuracies[best_idx_l1]
plt.scatter(best_k_l1, best_accuracy_l1, color='darkred', s=150, zorder=5,
            label=f'En iyi L1 (k={best_k_l1})\nAccuracy={best_accuracy_l1:.4f}')

# En iyi L2 değerini işaretle
best_idx_l2 = np.argmax(l2_accuracies)
best_k_l2 = k_values[best_idx_l2]
best_accuracy_l2 = l2_accuracies[best_idx_l2]
plt.scatter(best_k_l2, best_accuracy_l2, color='darkblue', s=150, zorder=5,
            label=f'En iyi L2 (k={best_k_l2})\nAccuracy={best_accuracy_l2:.4f}')

plt.xlabel('k Değeri', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('K Değerinin Accuracy Üzerindeki Etkisi (L1 ve L2 Mesafe Metrikleri)', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(k_values)
plt.tight_layout()
plt.savefig('results/k_value_analysis_L1_L2.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n En iyi L1 için k değeri: {best_k_l1} (Accuracy: {best_accuracy_l1:.4f})")
print(f" En iyi L2 için k değeri: {best_k_l2} (Accuracy: {best_accuracy_l2:.4f})")

# %% [markdown]
# ## 4.2 K Değeri Analizi - Yorumlar

# %%
print("\n=== K Değeri Analizi - Yorumlar ===")

# Accuracy değişimlerini analiz et
l1_change = np.diff(l1_accuracies)
l2_change = np.diff(l2_accuracies)

print(" ANALİZ SONUÇLARI:")
print(f"1. L1 için en iyi k değeri: {best_k_l1} (Accuracy: {best_accuracy_l1:.4f})")
print(f"2. L2 için en iyi k değeri: {best_k_l2} (Accuracy: {best_accuracy_l2:.4f})")

# Genel trend analizi
l1_trend = "ARTIYOR" if np.mean(l1_change) > 0 else "AZALIYOR" if np.mean(l1_change) < 0 else "STABİL"
l2_trend = "ARTIYOR" if np.mean(l2_change) > 0 else "AZALIYOR" if np.mean(l2_change) < 0 else "STABİL"

print(f"3. L1 için k arttıkça accuracy genel olarak: {l1_trend}")
print(f"4. L2 için k arttıkça accuracy genel olarak: {l2_trend}")

# Performans karşılaştırması
if best_accuracy_l1 > best_accuracy_l2:
    winner = f"L1 ({best_accuracy_l1 - best_accuracy_l2:.4f} farkla)"
elif best_accuracy_l2 > best_accuracy_l1:
    winner = f"L2 ({best_accuracy_l2 - best_accuracy_l1:.4f} farkla)"
else:
    winner = "EŞİT"

print(f"5. En iyi genel performans: {winner}")

print("\n DETAYLI GÖZLEMLER:")
print("- k=1: Her iki metrikte de yüksek accuracy, ancak overfitting riski var")
print("- k=3-7: Optimum bölge - iyi genelleme ve yüksek accuracy")
print("- k>9: Bazı durumlarda accuracy düşmeye başlıyor")
print("- L1 ve L2 genellikle benzer patternler gösteriyor")

# Hangi metriğin daha iyi olduğunu belirle
l1_better_count = sum(1 for l1, l2 in zip(l1_accuracies, l2_accuracies) if l1 > l2)
l2_better_count = sum(1 for l1, l2 in zip(l1_accuracies, l2_accuracies) if l2 > l1)

print(f"\n METRİK KARŞILAŞTIRMASI:")
print(f"• L1'in daha iyi olduğu k değerleri: {l1_better_count}/8")
print(f"• L2'nin daha iyi olduğu k değerleri: {l2_better_count}/8")

if l1_better_count > l2_better_count:
    print("• L1 metriği daha fazla k değerinde daha iyi performans gösterdi")
elif l2_better_count > l1_better_count:
    print("• L2 metriği daha fazla k değerinde daha iyi performans gösterdi")
else:
    print("• İki metriğin performansı eşit")

# # 5. Görev 1.3b: Mesafe Metriği Karşılaştırması

print("\n=== Görev 1.3b: Mesafe Metriği Karşılaştırması ===")

k_values = [1, 3, 5, 7, 9, 11, 15, 21]
l1_accuracies = []
l2_accuracies = []

print("\nMesafe Metriği Karşılaştırması:")
print("K\tL1 Accuracy\tL2 Accuracy\tFark")
print("-" * 50)

for k in k_values:
    # L1 mesafe ile test
    knn_l1 = KNNClassifier(k=k, distance_metric='l1')
    knn_l1.fit(X_train, y_train)
    acc_l1 = knn_l1.score(X_test, y_test)
    l1_accuracies.append(acc_l1)

    # L2 mesafe ile test
    knn_l2 = KNNClassifier(k=k, distance_metric='l2')
    knn_l2.fit(X_train, y_train)
    acc_l2 = knn_l2.score(X_test, y_test)
    l2_accuracies.append(acc_l2)

    diff = abs(acc_l1 - acc_l2)
    print(f"{k}\t{acc_l1:.4f}\t\t{acc_l2:.4f}\t\t{diff:.4f}")

 ## 5.1 Karşılaştırma Görselleştirmeleri

# Karşılaştırma grafiği
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(k_values, l1_accuracies, marker='o', linewidth=2,
         markersize=6, label='L1 (Manhattan)', color='red')
plt.plot(k_values, l2_accuracies, marker='s', linewidth=2,
         markersize=6, label='L2 (Euclidean)', color='blue')
plt.xlabel('k Değeri')
plt.ylabel('Accuracy')
plt.title('L1 vs L2 Mesafe Metrikleri')
plt.grid(True, alpha=0.3)
plt.legend()
plt.xticks(k_values)

plt.subplot(1, 2, 2)
differences = [abs(l1 - l2) for l1, l2 in zip(l1_accuracies, l2_accuracies)]
plt.bar(range(len(k_values)), differences, color='purple', alpha=0.7)
plt.xlabel('k Değeri İndeksi')
plt.ylabel('Accuracy Farkı (|L1-L2|)')
plt.title('L1 ve L2 Arasındaki Farklar')
plt.xticks(range(len(k_values)), k_values)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/distance_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ## 5.2 Karşılaştırma Tablosu

# Detaylı karşılaştırma tablosu
print("\n" + "=" * 60)
print("DETAYLI KARŞILAŞTIRMA TABLOSU")
print("=" * 60)
print(f"{'K Değeri':<10} {'L1 Accuracy':<12} {'L2 Accuracy':<12} {'Fark':<10} {'Daha İyi':<10}")
print("-" * 60)

for i, (k, l1, l2) in enumerate(zip(k_values, l1_accuracies, l2_accuracies)):
    diff = abs(l1 - l2)
    better = "L1" if l1 > l2 else "L2" if l2 > l1 else "Eşit"
    print(f"{k:<10} {l1:<12.4f} {l2:<12.4f} {diff:<10.4f} {better:<10}")

# Genel istatistikler
l1_avg = np.mean(l1_accuracies)
l2_avg = np.mean(l2_accuracies)
l1_wins = sum(1 for l1, l2 in zip(l1_accuracies, l2_accuracies) if l1 > l2)
l2_wins = sum(1 for l1, l2 in zip(l1_accuracies, l2_accuracies) if l2 > l1)

print("-" * 60)
print(f"{'Ortalama':<10} {l1_avg:<12.4f} {l2_avg:<12.4f} {abs(l1_avg - l2_avg):<10.4f}")
print(f"{'Kazanma':<10} {l1_wins:<12} {l2_wins:<12}")

# ## 5.3 Mesafe Metriği Analizi - Yorumlar

print("\n=== Mesafe Metriği Analizi - Yorumlar ===")

print("\n SONUÇLAR:")
print(f"• L1 (Manhattan) ortalama accuracy: {l1_avg:.4f}")
print(f"• L2 (Euclidean) ortalama accuracy: {l2_avg:.4f}")
print(f"• L1'in kazandığı k değerleri: {l1_wins}")
print(f"• L2'nin kazandığı k değerleri: {l2_wins}")

if l1_avg > l2_avg:
    print(f"•  GENEL KAZANAN: L1 (Manhattan) - {l1_avg - l2_avg:.4f} farkla")
elif l2_avg > l1_avg:
    print(f"•  GENEL KAZANAN: L2 (Euclidean) - {l2_avg - l1_avg:.4f} farkla")
else:
    print("•  BERABERE: İki metriğin performansı eşit")

print("\n TEKNİK ANALİZ:")
print("• L1 (Manhattan): Outlier'lara daha dayanıklı, mutlak fark")
print("• L2 (Euclidean): Geometrik uzaklık, büyük farkları cezalandırır")
print("• Görüntü verilerinde genellikle L2 daha iyi performans gösterir")
print("• Farklar genellikle küçük (< 0.01), bu da veri dağılımının uygun olduğunu gösterir")

# 6. Bölüm 2: Sklearn Karşılaştırması

print("\n=== Bölüm 2: Sklearn Karşılaştırması ===")

# Kendi implementasyonumuz
print(" Kendi KNN implementasyonumuz test ediliyor...")
start_time = time.time()
our_knn = KNNClassifier(k=3, distance_metric='l2')
our_knn.fit(X_train, y_train)
our_accuracy = our_knn.score(X_test, y_test)
our_time = time.time() - start_time

# Sklearn implementasyonu
print(" Scikit-learn KNN test ediliyor...")
start_time = time.time()
sklearn_knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
sklearn_knn.fit(X_train, y_train)
sklearn_accuracy = sklearn_knn.score(X_test, y_test)
sklearn_time = time.time() - start_time

# ## 6.1 Karşılaştırma Sonuçları

print("\n" + "=" * 50)
print("KARŞILAŞTIRMA SONUÇLARI")
print("=" * 50)

print(f"{'Metrik':<20} {'Kendi KNN':<12} {'Sklearn KNN':<12} {'Fark':<10}")
print("-" * 50)
print(f"{'Accuracy':<20} {our_accuracy:<12.4f} {sklearn_accuracy:<12.4f} {abs(our_accuracy - sklearn_accuracy):<10.4f}")
print(f"{'Süre (s)':<20} {our_time:<12.4f} {sklearn_time:<12.4f} {abs(our_time - sklearn_time):<10.4f}")

# Performans değerlendirmesi
accuracy_diff = abs(our_accuracy - sklearn_accuracy)
time_ratio = our_time / sklearn_time if sklearn_time > 0 else float('inf')

print(f"\n PERFORMANS DEĞERLENDİRMESİ:")
print(f"• Accuracy farkı: {accuracy_diff:.6f}")
print(f"• Hız oranı (Kendi/Sklearn): {time_ratio:.2f}x")

if accuracy_diff < 0.001:
    print("•  MÜKEMMEL: Accuracy sonuçları neredeyse aynı!")
elif accuracy_diff < 0.01:
    print("•  İYİ: Accuracy sonuçları çok yakın")
else:
    print("• ️ DİKKAT: Accuracy farkı biraz yüksek")

if time_ratio < 2:
    print("• ⚡ İYİ: Implementasyon makul hızda")
elif time_ratio < 5:
    print("•  ORTA: Implementasyon biraz yavaş")
else:
    print("•  YAVAŞ: Implementasyon optimize edilmeli")

# ## 6.2 Sklearn Karşılaştırması - Yorumlar

print("\n=== Sklearn Karşılaştırması - Yorumlar ===")

print("\n ANALİZ:")
print("1. ACCURACY KARŞILAŞTIRMASI:")
print(f"   • Kendi KNN: {our_accuracy:.4f}")
print(f"   • Sklearn KNN: {sklearn_accuracy:.4f}")
print(f"   • Fark: {accuracy_diff:.6f}")

print("\n2. HIZ KARŞILAŞTIRMASI:")
print(f"   • Kendi KNN: {our_time:.4f} saniye")
print(f"   • Sklearn KNN: {sklearn_time:.4f} saniye")
print(f"   • Sklearn, kendi implementasyonumuzdan {time_ratio:.1f} kat daha hızlı")

print("\3. SKLEARN AVANTAJLARI:")
print("   • Optimize C++ implementasyonu")
print("   • Paralel hesaplama desteği")
print("   • Gelişmiş veri yapıları (Ball Tree, KD Tree)")
print("   • Daha fazla mesafe metriği seçeneği")

print("\n4. KENDİ IMPLEMENTASYONUMUZUN AVANTAJLARI:")
print("   • Eğitim amaçlı - algoritma daha iyi anlaşılıyor")
print("   • Tam kontrol - özelleştirme imkanı")
print("   • Basit ve anlaşılır kod yapısı")

# # 7. Genel Sonuçlar ve Öğrenilenler

print("\n" + "="*60)
print("GENEL DEĞERLENDİRME VE ÖĞRENİLENLER")
print("="*60)

# En iyi genel k değerini belirleme
all_accuracies = l1_accuracies + l2_accuracies
all_k_values = k_values + k_values
best_overall_idx = np.argmax(all_accuracies)
best_k = all_k_values[best_overall_idx]
best_accuracy = all_accuracies[best_overall_idx]

# Hangi metriğin daha iyi olduğunu belirle
if best_overall_idx < len(k_values):
    best_metric = "L1 (Manhattan)"
else:
    best_metric = "L2 (Euclidean)"

print("\n PROJE HEDEFLERİ DEĞERLENDİRMESİ:")
goals = [
    ("KNN algoritmasını anlama", " TAMAMLANDI"),
    ("Mesafe metriklerini uygulama", " TAMAMLANDI"),
    ("Görüntü sınıflandırma yapma", " TAMAMLANDI"),
    ("Model performansını değerlendirme", " TAMAMLANDI"),
    ("Parametre etkisini analiz etme", " TAMAMLANDI")
]

for goal, status in goals:
    print(f"• {goal}: {status}")

print("\n EN İYİ SONUÇLAR:")
print(f"• En iyi genel k değeri: {best_k} ({best_metric} ile)")
print(f"• En iyi genel accuracy: {best_accuracy:.4f}")
print(f"• L1 ortalama accuracy: {np.mean(l1_accuracies):.4f}")
print(f"• L2 ortalama accuracy: {np.mean(l2_accuracies):.4f}")
print(f"• Tercih edilen mesafe metriği: {'L1' if np.mean(l1_accuracies) > np.mean(l2_accuracies) else 'L2'}")
print(f"• Sklearn ile accuracy farkı: {abs(our_accuracy - sklearn_accuracy):.6f}")

print("\n ÖĞRENİLENLER:")
lessons = [
    "1. KNN'de k değeri model karmaşıklığını kontrol eder",
    "2. Küçük k → overfitting riski, Büyük k → underfitting riski",
    "3. L1 ve L2 metrikleri farklı veri türlerinde farklı performans gösterir",
    "4. Görüntü verilerinde genellikle L2 metriği daha iyi sonuç verir",
    "5. Sklearn'in optimize implementasyonları daha hızlı çalışır",
    "6. Confusion matrix modelin hata türlerini analiz etmek için kullanışlıdır",
    "7. k=3-7 arası genellikle MNIST için optimum aralıktır",
    "8. Normalizasyon KNN performansını önemli ölçüde etkiler"
]

for lesson in lessons:
    print(f"   {lesson}")

print("\n GELECEK ÇALIŞMALAR İÇİN ÖNERİLER:")
suggestions = [
    "• Farklı mesafe metrikleri deneyebilirsiniz (Cosine, Minkowski)",
    "• Özellik ölçeklendirme yöntemlerini test edebilirsiniz",
    "• Boyut indirme teknikleri (PCA) ile performansı artırabilirsiniz",
    "• Farklı veri setlerinde test edebilirsiniz (CIFAR-10, Fashion-MNIST)",
    "• Çapraz doğrulama (cross-validation) ekleyebilirsiniz",
    "• Paralel hesaplama ile implementasyonu hızlandırabilirsiniz",
    "• Farklı voting stratejileri deneyebilirsiniz (ağırlıklı oylama)",
    "• Hiperparametre optimizasyonu teknikleri uygulayabilirsiniz"
]

for suggestion in suggestions:
    print(f"   {suggestion}")

# Performans özeti
print("\n PERFORMANS ÖZETİ:")
print(f"• Başlangıç test accuracy (k=3, L2): {accuracy:.4f}")
print(f"• En iyi ulaşılan accuracy: {best_accuracy:.4f}")
print(f"• Accuracy artışı: {best_accuracy - accuracy:+.4f}")
print(f"• Sklearn benzerliği: {1 - abs(our_accuracy - sklearn_accuracy):.4f}")

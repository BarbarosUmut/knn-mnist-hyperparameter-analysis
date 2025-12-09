import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from knn_classifier import KNNClassifier
import matplotlib.pyplot as plt
import time
from visualization import *

def load_data():
    """
    MNIST Digits veri setini yükler ve train/test'e böler
    """
    digits = load_digits()
    X = digits.data
    y = digits.target

    # Train-test split (%80 train, %20 test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Normalize (0-1 arası)
    X_train = X_train / 16.0
    X_test = X_test / 16.0

    return X_train, X_test, y_train, y_test


def test_mnist_basic():
    """
    Görev 1.2: MNIST üzerinde temel KNN testi
    """
    print("=" * 50)
    print("Görev 1.2: MNIST Digits Testi")
    print("=" * 50)

    # Veriyi yükle
    X_train, X_test, y_train, y_test = load_data()

    # KNN modelini oluştur (k=3, L2 mesafe)
    knn = KNNClassifier(k=3, distance_metric='l2')

    # Modeli eğit
    knn.fit(X_train, y_train)

    # Test accuracy hesapla
    accuracy = knn.score(X_test, y_test)
    print(f"Test Accuracy: {accuracy:.4f}")

    # Tahminler
    y_pred = knn.predict(X_test)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    # Görselleştirme
    plot_confusion_matrix(y_test, y_pred)
    plot_sample_predictions(X_test, y_test, y_pred)


def analyze_k_values():
    """
    Görev 1.3a: Farklı k değerlerinin etkisini analiz eder
    """
    print("\n" + "=" * 50)
    print("Görev 1.3a: K Değeri Analizi")
    print("=" * 50)

    X_train, X_test, y_train, y_test = load_data()
    k_values = [1, 3, 5, 7, 9, 11, 15, 21]
    l1_accuracies = []
    l2_accuracies = []

    print("K Değeri Analizi (L1 ve L2):")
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

    # Karşılaştırmalı grafik çiz
    plot_k_analysis_comparison(k_values, l1_accuracies, l2_accuracies)

    return k_values, l1_accuracies, l2_accuracies


def compare_distance_metrics():
    """
    Görev 1.3b: L1 ve L2 mesafe metriklerini karşılaştırır
    """
    print("\n" + "=" * 50)
    print("Görev 1.3b: Mesafe Metriği Karşılaştırması")
    print("=" * 50)

    X_train, X_test, y_train, y_test = load_data()
    k_values = [1, 3, 5, 7, 9, 11, 15, 21]
    l1_accuracies = []
    l2_accuracies = []

    print("Mesafe Metriği Karşılaştırması:")
    print("K\tL1\t\tL2\t\tFark")
    print("-" * 40)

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
        print(f"{k}\t{acc_l1:.4f}\t{acc_l2:.4f}\t{diff:.4f}")

    # Görselleştirme
    plot_distance_comparison(k_values, l1_accuracies, l2_accuracies)
    create_comparison_table(k_values, l1_accuracies, l2_accuracies)


def compare_with_sklearn():
    """
    Bölüm 2: Sklearn KNN ile karşılaştırma
    """
    print("\n" + "=" * 50)
    print("Bölüm 2: Sklearn Karşılaştırması")
    print("=" * 50)

    from sklearn.neighbors import KNeighborsClassifier

    X_train, X_test, y_train, y_test = load_data()

    # Kendi implementasyonumuz
    start_time = time.time()
    our_knn = KNNClassifier(k=3, distance_metric='l2')
    our_knn.fit(X_train, y_train)
    our_accuracy = our_knn.score(X_test, y_test)
    our_time = time.time() - start_time

    # Sklearn implementasyonu
    start_time = time.time()
    sklearn_knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
    sklearn_knn.fit(X_train, y_train)
    sklearn_accuracy = sklearn_knn.score(X_test, y_test)
    sklearn_time = time.time() - start_time

    print("Karşılaştırma Sonuçları:")
    print(f"Kendi KNN'imiz - Accuracy: {our_accuracy:.4f}, Süre: {our_time:.4f}s")
    print(f"Sklearn KNN - Accuracy: {sklearn_accuracy:.4f}, Süre: {sklearn_time:.4f}s")
    print(f"Accuracy Farkı: {abs(our_accuracy - sklearn_accuracy):.4f}")
    print(f"Süre Farkı: {abs(our_time - sklearn_time):.4f}s")


if __name__ == "__main__":
    # Tüm deneyleri çalıştır
    test_mnist_basic()
    analyze_k_values()
    compare_distance_metrics()
    compare_with_sklearn()
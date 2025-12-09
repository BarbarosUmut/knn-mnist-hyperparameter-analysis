import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """
    Confusion matrix görselleştirmesi
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=np.unique(y_true),
                yticklabels=np.unique(y_true))
    plt.title('Confusion Matrix')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_sample_predictions(X_test, y_test, y_pred, n_samples=10,
                            save_path='results/sample_predictions.png'):
    """
    Örnek tahminleri görselleştirir
    """
    # Rastgele örnekler seç
    indices = np.random.choice(len(X_test), n_samples, replace=False)

    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()

    for i, idx in enumerate(indices):
        # Görüntüyü göster
        axes[i].imshow(X_test[idx].reshape(8, 8), cmap='gray')

        # Gerçek ve tahmin edilen etiket
        true_label = y_test[idx]
        pred_label = y_pred[idx]

        # Doğru tahminler yeşil, yanlışlar kırmızı
        color = 'green' if true_label == pred_label else 'red'

        axes[i].set_title(f'Gerçek: {true_label}, Tahmin: {pred_label}',
                          color=color, fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_k_analysis(k_values, accuracies, save_path='results/k_value_analysis.png'):
    """
    K değeri analizi grafiği
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracies, marker='o', linewidth=2, markersize=8)

    # En iyi k değerini işaretle
    best_idx = np.argmax(accuracies)
    plt.scatter(k_values[best_idx], accuracies[best_idx],
                color='red', s=100, zorder=5,
                label=f'En iyi k={k_values[best_idx]}\nAccuracy={accuracies[best_idx]:.4f}')

    plt.xlabel('k Değeri')
    plt.ylabel('Accuracy')
    plt.title('K Değerinin Accuracy Üzerindeki Etkisi')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_k_analysis_comparison(k_values, l1_accuracies, l2_accuracies, save_path='results/k_value_analysis_L1_L2.png'):
    """
    K değeri analizi grafiği (L1 ve L2 karşılaştırmalı)
    """
    plt.figure(figsize=(12, 6))

    # L1 ve L2 çizgileri
    plt.plot(k_values, l1_accuracies, marker='o', linewidth=2,
             markersize=8, label='L1 (Manhattan)', color='red')
    plt.plot(k_values, l2_accuracies, marker='s', linewidth=2,
             markersize=8, label='L2 (Euclidean)', color='blue')

    # En iyi değerleri işaretle
    best_idx_l1 = np.argmax(l1_accuracies)
    best_idx_l2 = np.argmax(l2_accuracies)

    plt.scatter(k_values[best_idx_l1], l1_accuracies[best_idx_l1],
                color='darkred', s=150, zorder=5,
                label=f'En iyi L1 (k={k_values[best_idx_l1]})')

    plt.scatter(k_values[best_idx_l2], l2_accuracies[best_idx_l2],
                color='darkblue', s=150, zorder=5,
                label=f'En iyi L2 (k={k_values[best_idx_l2]})')

    plt.xlabel('k Değeri')
    plt.ylabel('Accuracy')
    plt.title('K Değerinin Accuracy Üzerindeki Etkisi (L1 ve L2 Mesafe Metrikleri)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(k_values)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_distance_comparison(k_values, l1_accuracies, l2_accuracies,
                             save_path='results/distance_comparison.png'):
    """
    L1 ve L2 mesafe metriklerini karşılaştırır
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, l1_accuracies, marker='o', linewidth=2,
             markersize=8, label='L1 (Manhattan)')
    plt.plot(k_values, l2_accuracies, marker='s', linewidth=2,
             markersize=8, label='L2 (Euclidean)')

    plt.xlabel('k Değeri')
    plt.ylabel('Accuracy')
    plt.title('L1 ve L2 Mesafe Metriklerinin Karşılaştırması')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_comparison_table(k_values, l1_accuracies, l2_accuracies,
                            save_path='results/comparison_table.png'):
    """
    Karşılaştırma tablosu oluşturur
    """
    # Tablo verisi
    table_data = []
    for k, l1, l2 in zip(k_values, l1_accuracies, l2_accuracies):
        diff = abs(l1 - l2)
        table_data.append([k, f"{l1:.4f}", f"{l2:.4f}", f"{diff:.4f}"])

    # Tablo oluşturma
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(cellText=table_data,
                     colLabels=['K Değeri', 'L1 Accuracy', 'L2 Accuracy', 'Fark'],
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    plt.title('L1 ve L2 Mesafe Metrikleri Karşılaştırması')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
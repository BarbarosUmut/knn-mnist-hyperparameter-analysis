import numpy as np
from collections import Counter


class KNNClassifier:
    """
    K-En Yakın Komşuluk (K-Nearest Neighbors) Sınıflandırıcı
    """

    def __init__(self, k=3, distance_metric='l2'):
        """
        KNN sınıflandırıcıyı başlatır

        Parameters:
        -----------
        k : int
            Komşu sayısı
        distance_metric : str
            Mesafe metriği ('l1' veya 'l2')
        """
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Training verisini kaydeder
        """
        self.X_train = X
        self.y_train = y

    def compute_distances(self, X):
        """
        Test örnekleri ile training örnekleri arasındaki mesafeleri hesaplar
        """
        n_test = X.shape[0]
        n_train = self.X_train.shape[0]
        distances = np.zeros((n_test, n_train))

        if self.distance_metric == 'l1':
            # L1 (Manhattan) mesafe
            for i in range(n_test):
                distances[i, :] = np.sum(np.abs(self.X_train - X[i]), axis=1)
        elif self.distance_metric == 'l2':
            # L2 (Euclidean) mesafe
            for i in range(n_test):
                distances[i, :] = np.sqrt(np.sum((self.X_train - X[i]) ** 2, axis=1))
        else:
            raise ValueError(f"Bilinmeyen mesafe metriği: {self.distance_metric}")

        return distances

    def predict(self, X):
        """
        Test örnekleri için tahmin yapar
        """
        distances = self.compute_distances(X)
        n_test = X.shape[0]
        predictions = np.zeros(n_test)

        for i in range(n_test):
            # En yakın k komşunun indekslerini al
            k_indices = np.argsort(distances[i])[:self.k]
            k_nearest_labels = self.y_train[k_indices]
            # Majority voting ile sınıf tahmini
            most_common = Counter(k_nearest_labels).most_common(1)
            predictions[i] = most_common[0][0]

        return predictions

    def score(self, X, y):
        """
        Model accuracy'sini hesaplar
        """
        predictions = self.predict(X)
        return np.mean(predictions == y)
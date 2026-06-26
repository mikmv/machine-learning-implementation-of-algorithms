# 1. ИМПОРТ БИБЛИОТЕК И ПОДГОТОВКА СРЕДЫ
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Импорт датасета
from sklearn.datasets import fetch_california_housing

# Импорт инструментов для обработки данных
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Импорт моделей
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans

# Импорт метрик
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix

# Настройка стиля графиков
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("Библиотеки успешно загружены.")

# ==========================================
# 2. ПОДГОТОВКА ДАННЫХ (Data Processing)
# ==========================================

# Загрузка данных California Housing
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print(f"\nДанные загружены. Размер таблицы: {df.shape}")
print("Первые 5 строк:")
print(df.head())

# --- Подготовка данных для РЕГРЕССИИ ---
# Цель: Предсказать точную стоимость (MedHouseVal)
X = df.drop('MedHouseVal', axis=1)  # Признаки
y_reg = df['MedHouseVal']           # Целевая переменная (число)

# --- Подготовка данных для КЛАССИФИКАЦИИ ---
# Цель: Предсказать, является ли жилье "Дорогим" (класс 1) или "Дешевым" (класс 0)
# Используем медианную цену как порог разделения
median_price = y_reg.median()
y_class = (y_reg > median_price).astype(int)

print(f"\nПорог разделения цены для классификации: {median_price:.3f} ($100k)")
print(f"Баланс классов:\n{y_class.value_counts()}")

# Масштабирование данных (Критически важно для Логистической регрессии, SVM и Нейросетей)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Разделение на обучающую и тестовую выборки
# X_train, X_test - данные (масштабированные)
# y_train_reg, y_test_reg - ответы для регрессии (числа)
# y_train_cls, y_test_cls - ответы для классификации (0 или 1)
X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls = train_test_split(
    X_scaled, y_reg, y_class, test_size=0.2, random_state=42
)

# ==========================================
# 3. РЕАЛИЗАЦИЯ АЛГОРИТМОВ
# ==========================================

print("\n--- НАЧАЛО ОБУЧЕНИЯ МОДЕЛЕЙ ---")

# ------------------------------------------
# 3.1 Линейная Регрессия (Linear Regression)
# ------------------------------------------
print("Обучение Линейной регрессии...")
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train_reg)
y_pred_reg = lin_reg.predict(X_test)

# Оценка регрессии
mse = mean_squared_error(y_test_reg, y_pred_reg)
r2 = r2_score(y_test_reg, y_pred_reg)

# ------------------------------------------
# 3.2 Логистическая Регрессия (Logistic Regression)
# ------------------------------------------
print("Обучение Логистической регрессии...")
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train_cls)
y_pred_log = log_reg.predict(X_test)

# ------------------------------------------
# 3.3 Метод опорных векторов (SVM)
# ------------------------------------------
# Для ускорения работы на большом датасете берем подвыборку (первые 5000 точек для обучения),
# иначе SVM может считаться очень долго.
print("Обучение SVM (это может занять время)...")
X_train_sub = X_train[:5000]
y_train_cls_sub = y_train_cls[:5000]

svm_model = SVC(kernel='rbf', random_state=42) # rbf ядро часто лучше линейного
svm_model.fit(X_train_sub, y_train_cls_sub)
y_pred_svm = svm_model.predict(X_test)

# ------------------------------------------
# 3.4 Нейронная сеть (MLP)
# ------------------------------------------
print("Обучение Нейронной сети...")
mlp_model = MLPClassifier(hidden_layer_sizes=(30, 30), max_iter=500, random_state=42)
mlp_model.fit(X_train, y_train_cls)
y_pred_mlp = mlp_model.predict(X_test)

# ------------------------------------------
# 3.5 Кластеризация (K-Means)
# ------------------------------------------
print("Выполнение Кластеризации...")
# Попробуем найти 3 географических кластера
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled) # Используем все признаки
clusters = kmeans.labels_

# ==========================================
# 4. ВИЗУАЛИЗАЦИЯ И ОЦЕНКА РЕЗУЛЬТАТОВ
# ==========================================

print("\n--- РЕЗУЛЬТАТЫ И ВИЗУАЛИЗАЦИЯ ---\n")

# --- Визуализация 1: Регрессия ---
plt.figure(figsize=(10, 5))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.3, color='blue', s=10)
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
plt.xlabel('Реальная цена')
plt.ylabel('Предсказанная цена')
plt.title(f'Линейная регрессия: R2 Score = {r2:.3f}')
plt.show()

print(f"Метрики регрессии: MSE = {mse:.3f}, R2 = {r2:.3f}")
print("-" * 50)

# --- Сравнительный анализ классификаторов (LogReg, SVM, MLP) ---
models_metrics = {
    'Logistic Regression': accuracy_score(y_test_cls, y_pred_log),
    'SVM (Subsampled)': accuracy_score(y_test_cls, y_pred_svm),
    'Neural Network': accuracy_score(y_test_cls, y_pred_mlp)
}

results_df = pd.DataFrame(list(models_metrics.items()), columns=['Model', 'Accuracy'])
print("\nТочность классификации (Дорогое vs Дешевое жилье):")
print(results_df)

plt.figure(figsize=(8, 5))
sns.barplot(x='Model', y='Accuracy', data=results_df, palette='viridis')
plt.ylim(0.5, 1.0) # Масштабируем ось Y для наглядности
plt.title('Сравнение точности моделей классификации')
plt.show()

# --- Визуализация 2: Матрица ошибок (Logistic Regression) ---
# Посмотрим, как Логистическая регрессия справляется с разделением
cm = confusion_matrix(y_test_cls, y_pred_log)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cheap', 'Expensive'], yticklabels=['Cheap', 'Expensive'])
plt.title('Матрица ошибок - Logistic Regression')
plt.xlabel('Предсказано')
plt.ylabel('Реально')
plt.show()

# --- Визуализация 3: Кластеризация (Географическая) ---
# Поскольку в датасете есть Latitude и Longitude, построим карту!
# Мы берем координаты из ОРИГИНАЛЬНОГО (не масштабированного) датасета для красоты осей
plt.figure(figsize=(10, 8))
plt.scatter(df['Latitude'], df['Longitude'], c=clusters, cmap='plasma', alpha=0.5, s=10)
plt.title('Результат K-Means: Географические кластеры Калифорнии')
plt.xlabel('Latitude (Широта)')
plt.ylabel('Longitude (Долгота)')
plt.show()

print("Работа выполнена успешно.")

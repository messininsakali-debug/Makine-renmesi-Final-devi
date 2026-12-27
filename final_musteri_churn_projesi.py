"""
Amaç:
    Uçtan uca bir makine öğrenmesi sınıflandırma projesi olarak müşteri ayrılma (churn)
    tahmini gerçekleştirmek. Proje kapsamında veri inceleme, eksik ve aykırı değer
    yönetimi, encoding, ölçekleme, öznitelik mühendisliği ve seçimi, stratified
    train/validation/test ayrımı, çoklu model karşılaştırması, çapraz doğrulama,
    GridSearchCV ile hiperparametre ayarlama, test değerlendirmesi ve açıklanabilirlik
    (feature importance & katsayı yorumu) adımları uygulanmaktadır.

Kullanılan Kütüphaneler:
    - numpy, pandas
    - matplotlib, seaborn
    - scikit-learn (ColumnTransformer, Pipeline, SimpleImputer, OneHotEncoder,
      StandardScaler, StratifiedKFold, cross_val_score, GridSearchCV,
      LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier,
      RandomForestClassifier, metrikler)

Çalıştırma Adımları:
    1. pip install -r requirements.txt
    2. python final_musteri_churn_projesi.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ==============================================================================
# 2. Veri Setinin Oluşturulması ve Problem Tanımı
# ==============================================================================
# Problem: Bir abonelik hizmeti sunan şirketin müşterilerinin hizmeti bırakıp
# bırakmayacağını (churn) tahmin etmek.
# 3. Hedef değişken: "churn" (0 = kalır, 1 = ayrılır) -> İkili Sınıflandırma Problemi

rng = np.random.default_rng(42)
n_samples = 400

yas = rng.integers(18, 68, size=n_samples)
gelir = rng.normal(loc=48000, scale=16000, size=n_samples).clip(15000, 110000).round(0)
abonelik_suresi = rng.integers(1, 61, size=n_samples)  # ay cinsinden
destek_talebi_sayisi = rng.poisson(lam=2.3, size=n_samples).clip(0, 10)
aylik_ucret = rng.normal(loc=450, scale=140, size=n_samples).clip(150, 1000).round(2)
sehir = rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa"], size=n_samples, p=[0.40, 0.25, 0.20, 0.15])
uyelik_tipi = rng.choice(["Temel", "Standart", "Premium"], size=n_samples, p=[0.45, 0.35, 0.20])

# Gerçekçi churn olasılığı üretimi
logit = (
    -0.9
    + 0.48 * destek_talebi_sayisi
    - 0.045 * abonelik_suresi
    + 0.0025 * (aylik_ucret - 450)
    - 0.00002 * (gelir - 48000)
    + np.where(uyelik_tipi == "Temel", 0.65, np.where(uyelik_tipi == "Premium", -0.65, 0.0))
    + np.where(sehir == "İstanbul", 0.15, 0.0)
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = rng.binomial(1, churn_prob)

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "aylik_ucret": aylik_ucret,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn,
})

# Eksik ve aykırı değer senaryosunu göstermek için kontrollü eklemeler
df.loc[rng.choice(df.index, size=8, replace=False), "gelir"] = np.nan
df.loc[rng.choice(df.index, size=5, replace=False), "sehir"] = np.nan
df.loc[df.index[:2], "gelir"] = [250000.0, 280000.0]  # Uç (aykırı) gelir değerleri

# ==============================================================================
# 4. Temel Veri İnceleme
# ==============================================================================
print("=== 1. TEMEL VERİ İNCELEME ===")
print("İlk 5 satır:\n", df.head())
print(f"\nSatır ve sütun sayısı: {df.shape}")
print("\nVeri tipleri:\n", df.dtypes)
print("\nTemel istatistikler:\n", df.describe().round(2))
print("\nHedef değişken (churn) dağılımı:\n", df["churn"].value_counts())
print("\nHedef değişken oranları:\n", df["churn"].value_counts(normalize=True).round(4))

# ==============================================================================
# 5. Eksik Değer Kontrolü
# ==============================================================================
print("\n=== 2. EKSİK DEĞER KONTROLÜ ===")
print(df.isna().sum())
# Not: Eksik değerler Pipeline içindeki SimpleImputer ile yalnızca train
# istatistikleri kullanılarak doldurulacaktır (veri sızıntısını önlemek için).

# ==============================================================================
# 7. Aykırı Değer İnceleme ve Sınırlandırma (IQR / Winsorization)
# ==============================================================================
print("\n=== 3. AYKIRI DEĞER İNCELEME (GELİR) ===")
q1 = df["gelir"].quantile(0.25)
q3 = df["gelir"].quantile(0.75)
iqr = q3 - q1
lower_bound = max(0, q1 - 1.5 * iqr)
upper_bound = q3 + 1.5 * iqr
outlier_count = ((df["gelir"] < lower_bound) | (df["gelir"] > upper_bound)).sum()
print(f"Gelir IQR alt sınır: {lower_bound:.2f}, üst sınır: {upper_bound:.2f}, aykırı sayı: {outlier_count}")

# Aykırı değerleri silmek yerine üst/alt sınırlarla baskılayalım (clip)
df["gelir"] = df["gelir"].clip(lower=lower_bound, upper=upper_bound)

# ==============================================================================
# 9. Öznitelik Mühendisliği (En az 2 anlamlı öznitelik)
# ==============================================================================
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)
df["toplam_harcama_tahmini"] = (df["aylik_ucret"] * df["abonelik_suresi"]).round(2)
df["ucret_gelir_orani"] = (df["aylik_ucret"] / (df["gelir"] / 12)).round(4)

# ==============================================================================
# 10. Öznitelik Seçimi (Korelasyon Analizi)
# ==============================================================================
print("\n=== 4. ÖZNİTELİK SEÇİMİ (KORELASYON ANALİZİ) ===")
corr_with_target = df.select_dtypes(include=[np.number]).corr()["churn"].drop("churn").sort_values(key=abs, ascending=False)
print("Hedef değişken (churn) ile mutlak korelasyonlar:\n", corr_with_target.round(4))

# Çok düşük korelasyona (|r| < 0.03) sahip sayısal değişken varsa elenebilir
selected_num_cols = [
    col for col in ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "aylik_ucret", "abonelik_yili", "toplam_harcama_tahmini", "ucret_gelir_orani"]
    if abs(corr_with_target.get(col, 0)) >= 0.03
]
cat_cols = ["sehir", "uyelik_tipi", "destek_talebi_var_mi"]
print("\nSeçilen sayısal öznitelikler:", selected_num_cols)
print("Seçilen kategorik öznitelikler:", cat_cols)

# ==============================================================================
# 11. Stratified Train / Validation / Test Ayrımı (%60 / %20 / %20)
# ==============================================================================
X = df[selected_num_cols + cat_cols]
y = df["churn"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)
print(f"\nVeri bölümleme -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# ==============================================================================
# 6 & 8. Ön İşleme Pipeline (Imputer + Scaling + One-Hot Encoding)
# ==============================================================================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, selected_num_cols),
    ("cat", categorical_transformer, cat_cols),
])

# ==============================================================================
# 12 & 13. Model Eğitimi, Çapraz Doğrulama ve Validation Karşılaştırması
# ==============================================================================
models = {
    "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=9),
    "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
val_rows = []
trained_pipelines = {}

print("\n=== 5. MODEL KARŞILAŞTIRMASI (CV & VALIDATION) ===")
for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", clf),
    ])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_val_pred = pipe.predict(X_val)
    val_rows.append({
        "Model": name,
        "CV_F1_Mean": round(cv_scores.mean(), 4),
        "Val_Accuracy": round(accuracy_score(y_val, y_val_pred), 4),
        "Val_Precision": round(precision_score(y_val, y_val_pred, zero_division=0), 4),
        "Val_Recall": round(recall_score(y_val, y_val_pred, zero_division=0), 4),
        "Val_F1": round(f1_score(y_val, y_val_pred, zero_division=0), 4),
    })

val_df = pd.DataFrame(val_rows).sort_values(by="Val_F1", ascending=False)
print(val_df.to_string(index=False))

best_model_name = val_df.iloc[0]["Model"]
print(f"\nValidation F1 skoruna göre seçilen model: {best_model_name}")

# ==============================================================================
# 14. Seçilen En İyi Model İçin GridSearchCV ile Hiperparametre Ayarlama
# ==============================================================================
print("\n=== 6. HİPERPARAMETRE AYARLAMA (GridSearchCV) ===")
param_grids = {
    "LogisticRegression": {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__penalty": ["l2"],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__metric": ["euclidean", "manhattan"],
    },
    "DecisionTree": {
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_samples_split": [2, 5, 10],
    },
    "RandomForest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_split": [2, 5],
    },
}

X_train_val = pd.concat([X_train, X_val], axis=0)
y_train_val = pd.concat([y_train, y_val], axis=0)

base_pipe = Pipeline(steps=[
    ("prep", preprocessor),
    ("model", models[best_model_name]),
])

grid_search = GridSearchCV(
    estimator=base_pipe,
    param_grid=param_grids[best_model_name],
    cv=cv,
    scoring="f1",
    n_jobs=-1,
)
grid_search.fit(X_train_val, y_train_val)

print("En iyi parametreler:", grid_search.best_params_)
print(f"En iyi CV F1 skoru: {grid_search.best_score_:.4f}")

# ==============================================================================
# 15. Final Modelin Test Seti Üzerinde Değerlendirilmesi
# ==============================================================================
print("\n=== 7. TEST SETİ DEĞERLENDİRMESİ ===")
final_model = grid_search.best_estimator_
y_test_pred = final_model.predict(X_test)

cm = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:\n", cm)
print(f"Test Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Test Precision: {precision_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"Test Recall   : {recall_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"Test F1-Score : {f1_score(y_test, y_test_pred, zero_division=0):.4f}")
print("\nSınıflandırma Raporu:\n", classification_report(y_test, y_test_pred, target_names=["Kalır (0)", "Ayrılır (1)"]))

# ==============================================================================
# 17. Bonus: Açıklanabilirlik (Feature Importance / Katsayı Yorumu)
# ==============================================================================
print("=== 8. AÇIKLANABİLİRLİK (ÖZNİTELİK ETKİLERİ) ===")
ohe = final_model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
feature_names = selected_num_cols + list(ohe.get_feature_names_out(cat_cols))
clf_step = final_model.named_steps["model"]

if hasattr(clf_step, "feature_importances_"):
    importances = pd.Series(clf_step.feature_importances_, index=feature_names).sort_values(ascending=False)
    print("En önemli 8 öznitelik (Feature Importance):\n", importances.head(8).round(4))
elif hasattr(clf_step, "coef_"):
    coefs = pd.Series(clf_step.coef_[0], index=feature_names).sort_values(key=abs, ascending=False)
    print("En etkili 8 öznitelik (Model Katsayıları):\n", coefs.head(8).round(4))

# ==============================================================================
# 16. Sonuç Yorumu
# ==============================================================================
print("\n=== 9. SONUÇ YORUMU ===")
print(
    f"En iyi model {best_model_name} olarak seçilmiştir. "
    "Destek talebi sayısı, abonelik süresi, toplam harcama tahmini ve üyelik tipi "
    "churn riskini belirlemede öne çıkan değişkenlerdir. Veri setinin sentetik ve "
    "orta ölçekli olması nedeniyle gerçek iş ortamında daha büyük ve zamansal "
    "davranış verileriyle (son giriş tarihi, ödeme gecikmesi vb.) modelin "
    "genelleme başarımı daha da artırılabilir."
)

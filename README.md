# Makine-ogrenmesi-Final-odevi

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

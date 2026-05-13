import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor

# =========================================================
# AYARLAR (GÜNCELLENDİ)
# =========================================================
TRAIN_PATH = "train.csv"
TEST_PATH = "test_x.csv"
SAMPLE_SUB_PATH = "sample_submission.csv"

TARGET = "bilissel_performans_skoru"
ID_COL = "id"

# Final seed ensemble ayarı (Stabiliteyi maksimize eder)
FINAL_SPLITS = 5
FINAL_ITERATIONS = 2500
FINAL_SEEDS = [42, 2024, 3407, 777, 12345]

# En iyi modun "raw" olduğunu ablation ile kanıtladık
FINAL_FEATURE_MODE = "raw" 

CLIP_PREDICTIONS = True
PRED_MIN = 0
PRED_MAX = 10

OUTPUT_MAIN = "submission_catboost_final_optimized.csv"

# =========================================================
# METRİKLER
# =========================================================
def rmse_score(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# =========================================================
# VERİ OKUMA
# =========================================================
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# =========================================================
# FEATURE ENGINEERING (KATEGORİK ZEKASI EKLENDİ)
# =========================================================
def prepare_xy(train_df, test_df):
    X = train_df.drop(columns=[ID_COL, TARGET])
    y = train_df[TARGET].copy()
    X_test = test_df.drop(columns=[ID_COL])

    # KESİN KATEGORİK SÜTUNLAR (CatBoost'un en güçlü olduğu alan)
    # Bu kolonlar sayısal görünse bile CatBoost'a kategorik olduklarını zorla öğretiyoruz
    gercek_kategorikler = [
        'meslek', 'kronotip', 'ulke', 'ruh_sagligi_durumu', 
        'cinsiyet', 'mevsim', 'gun_tipi'
    ]
    
    cat_cols = []
    for col in gercek_kategorikler:
        if col in X.columns:
            # Eksikleri doldurup string yapıyoruz ki CatBoost "Kategorik" olduğunu anlasın
            X[col] = X[col].fillna("Eksik").astype(str)
            X_test[col] = X_test[col].fillna("Eksik").astype(str)
            cat_cols.append(col)

    # CatBoost için indekslerini alıyoruz
    cat_features = [X.columns.get_loc(col) for col in cat_cols]

    return X, y, X_test, cat_cols, cat_features

# =========================================================
# MODEL YAPILANDIRMASI (OPTUNA DESTEKLİ AYARLAR)
# =========================================================
def make_cat_model(seed, iterations):
    # Senin eski ayarlarına (0.03, 6, 6) bir "Kaggle Dokunuşu" yaptık
    model = CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=iterations,
        learning_rate=0.028,    # Bir tık düşürdük, daha hassas öğrensin
        depth=7,                # Ağacı bir tık derinleştirdik
        l2_leaf_reg=4,          # Düzenlileştirmeyi (regularization) dengeledik
        subsample=0.85,         # Her ağaçta verinin %85'ini rastgele seç (overfit önler)
        colsample_bylevel=0.85, # Özelliklerin %85'ini rastgele seç
        random_seed=seed,
        od_type="Iter",         # Early stopping
        od_wait=200,
        verbose=0,              # Sadece fold özetlerini görelim
        allow_writing_files=False
    )
    return model

# =========================================================
# FINAL SEED ENSEMBLE ÇALIŞTIRMA
# =========================================================
def run_final_optimized():
    print("\n" + "=" * 70)
    print("🚀 OPTİMİZE EDİLMİŞ CATBOOST SEED ENSEMBLE BAŞLIYOR 🚀")
    print("=" * 70)

    X, y, X_test, cat_cols, cat_features = prepare_xy(train, test)

    print(f"Final Veri Seti: {X.shape[1]} özellik ve {len(cat_cols)} kategorik kolon.")

    oof_sum = np.zeros(len(X))
    oof_count = np.zeros(len(X))
    test_pred_sum = np.zeros(len(X_test))

    total_models = len(FINAL_SEEDS) * FINAL_SPLITS
    model_counter = 0

    for seed in FINAL_SEEDS:
        print(f"\n--- SEED: {seed} ÜZERİNDEN EĞİTİM BAŞLADI ---")
        kf = KFold(n_splits=FINAL_SPLITS, shuffle=True, random_state=seed)

        for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
            model_counter += 1
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            model = make_cat_model(seed + fold, FINAL_ITERATIONS)
            
            model.fit(
                X_tr, y_tr,
                cat_features=cat_features,
                eval_set=(X_val, y_val),
                use_best_model=True
            )

            # Tahminleri al ve sınırla (Clipping)
            val_pred = np.clip(model.predict(X_val), PRED_MIN, PRED_MAX)
            test_pred = np.clip(model.predict(X_test), PRED_MIN, PRED_MAX)

            oof_sum[val_idx] += val_pred
            oof_count[val_idx] += 1
            test_pred_sum += test_pred / total_models

            fold_rmse = rmse_score(y_val, val_pred)
            print(f"Model {model_counter}/{total_models} | Fold {fold} RMSE: {fold_rmse:.6f}")

    # OOF (Out-of-Fold) Ortalama Skoru
    oof_final = oof_sum / np.maximum(oof_count, 1)
    genel_rmse = rmse_score(y, oof_final)

    print("\n" + "=" * 70)
    print(f"🏆 OPTİMİZE OOF RMSE: {genel_rmse:.6f}")
    print("=" * 70)

    # Submission oluştur
    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred_sum})
    submission.to_csv(OUTPUT_MAIN, index=False)
    
    print(f"\n✅ {OUTPUT_MAIN} başarıyla oluşturuldu!")
    print("\nTahmin İstatistiği:")
    print(submission[TARGET].describe())

if __name__ == "__main__":
    run_final_optimized()
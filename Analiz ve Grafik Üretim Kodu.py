import glob
import json
import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

def tr_to_float(series):
    """Türkçe sayı formatını (1.234,56) float'a çevirir."""
    return (
        series.astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        .astype(float)
    )

def load_and_merge_epias():
    """Klasördeki EPİAŞ CSV parçalarını okuyup birleştirir."""
    if os.path.exists("merged_susurluk_2025.csv"):
        print("Mevcut merged_susurluk_2025.csv bulundu, doğrudan yükleniyor...")
        df = pd.read_csv("merged_susurluk_2025.csv", parse_dates=["datetime"])
        return df.sort_values("datetime").reset_index(drop=True)

    print("Ham EPİAŞ CSV dosyaları birleştiriliyor...")
    prod_files = sorted(glob.glob("*Uretim*.csv") + glob.glob("*Üretim*.csv"))
    ptf_files = sorted(glob.glob("*Piyasa_Takas_Fiyati*.csv"))
    smf_files = sorted(glob.glob("*PTF_SMF_ve_SDF*.csv"))

    if not (prod_files and ptf_files and smf_files):
        raise FileNotFoundError(
            "Lütfen EPİAŞ CSV dosyalarını (Üretim, PTF, PTF_SMF_ve_SDF) bu script ile aynı klasöre koyun."
        )

    def read_csv_list(files):
        dfs = []
        for f in files:
            try:
                tmp = pd.read_csv(f, sep=";", encoding="utf-8-sig")
            except Exception:
                tmp = pd.read_csv(f, sep=",", encoding="utf-8-sig")
            dfs.append(tmp)
        return pd.concat(dfs, ignore_index=True)

    df_prod = read_csv_list(prod_files)
    df_ptf = read_csv_list(ptf_files)
    df_smf = read_csv_list(smf_files)

    # Tarih + Saat standardizasyonu
    for d in [df_prod, df_ptf, df_smf]:
        d["datetime"] = pd.to_datetime(
            d["Tarih"].astype(str) + " " + d["Saat"].astype(str),
            dayfirst=True,
            errors="coerce",
        )
        d.dropna(subset=["datetime"], inplace=True)
        d.drop_duplicates(subset=["datetime"], inplace=True)

    # Sütun isimlerini temizle
    wind_col = [c for c in df_prod.columns if "Rüzgar" in c or "Ruzgar" in c][0]
    df_prod["wind_mwh"] = tr_to_float(df_prod[wind_col])

    ptf_col = [c for c in df_ptf.columns if "PTF" in c][0]
    df_ptf["ptf"] = tr_to_float(df_ptf[ptf_col])

    smf_col = [c for c in df_smf.columns if "SMF" in c and "Fark" not in c][0]
    pos_col = [c for c in df_smf.columns if "Pozitif" in c][0]
    neg_col = [c for c in df_smf.columns if "Negatif" in c][0]

    df_smf["smf"] = tr_to_float(df_smf[smf_col])
    df_smf["pos_imb_price"] = tr_to_float(df_smf[pos_col])
    df_smf["neg_imb_price"] = tr_to_float(df_smf[neg_col])

    df = (
        df_prod[["datetime", "wind_mwh"]]
        .merge(df_ptf[["datetime", "ptf"]], on="datetime", how="inner")
        .merge(
            df_smf[["datetime", "smf", "pos_imb_price", "neg_imb_price"]],
            on="datetime",
            how="inner",
        )
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    df.to_csv("merged_susurluk_2025.csv", index=False)
    print(f"Birleştirme tamamlandı: {len(df)} saat -> merged_susurluk_2025.csv")
    return df

def build_features(df):
    """Veri sızıntısız (en az 24 saat gecikmeli) zaman serisi özellikleri."""
    d = df.copy()
    d["hour"] = d["datetime"].dt.hour
    d["dow"] = d["datetime"].dt.dayofweek
    d["month"] = d["datetime"].dt.month

    for lag in [24, 48, 72, 168]:
        d[f"wind_lag_{lag}"] = d["wind_mwh"].shift(lag)

    d["wind_roll_24"] = d["wind_mwh"].shift(24).rolling(24).mean()
    d["wind_roll_168"] = d["wind_mwh"].shift(24).rolling(168).mean()
    d["wind_std_24"] = d["wind_mwh"].shift(24).rolling(24).std()

    d["ptf_lag_24"] = d["ptf"].shift(24)
    d["ptf_roll_24"] = d["ptf"].shift(24).rolling(24).mean()
    d["spread"] = d["smf"] - d["ptf"]
    d["spread_lag_24"] = d["spread"].shift(24)
    d["spread_roll_24"] = d["spread"].shift(24).rolling(24).mean()

    d.dropna(inplace=True)
    return d.reset_index(drop=True)

def calc_net_revenue(actual, bid, ptf, pos_price, neg_price):
    gop_rev = bid * ptf
    delta = actual - bid
    imb_cash = np.where(delta >= 0, delta * pos_price, delta * neg_price)
    return gop_rev, imb_cash, gop_rev + imb_cash

def main():
    df_raw = load_and_merge_epias()
    df = build_features(df_raw)

    features = [
        "hour", "dow", "month",
        "wind_lag_24", "wind_lag_48", "wind_lag_72", "wind_lag_168",
        "wind_roll_24", "wind_roll_168", "wind_std_24",
        "ptf_lag_24", "ptf_roll_24", "spread_lag_24", "spread_roll_24",
    ]

    split_idx = int(len(df) * 0.70)
    train, test = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    # Modeller
    ridge = Ridge(alpha=50.0)
    hgb = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)

    ridge.fit(train[features], train["wind_mwh"])
    hgb.fit(train[features], train["wind_mwh"])

    pred_ridge = np.clip(ridge.predict(test[features]), 0, None)
    pred_hgb = np.clip(hgb.predict(test[features]), 0, None)
    pred_ens = 0.5 * pred_ridge + 0.5 * pred_hgb

    test["pred_ens"] = pred_ens
    test["bid_pers"] = test["wind_lag_24"]
    test["bid_raw"] = pred_ens

    # Risk Ayarlı Teklif (Raporlanan katsayılar)
    k_spread, k_std = -0.175, -0.175
    spread_norm = test["spread_roll_24"] / (test["ptf_roll_24"] + 1e-6)
    std_norm = test["wind_std_24"] / (test["wind_roll_24"] + 1e-6)
    mult = np.clip(1.0 + k_spread * spread_norm + k_std * std_norm, 0.5, 1.5)
    test["bid_risk"] = np.clip(pred_ens * mult, 0, None)

    # Finansal Simülasyon
    _, _, test["net_pers"] = calc_net_revenue(test["wind_mwh"], test["bid_pers"], test["ptf"], test["pos_imb_price"], test["neg_imb_price"])
    _, _, test["net_raw"] = calc_net_revenue(test["wind_mwh"], test["bid_raw"], test["ptf"], test["pos_imb_price"], test["neg_imb_price"])
    _, _, test["net_risk"] = calc_net_revenue(test["wind_mwh"], test["bid_risk"], test["ptf"], test["pos_imb_price"], test["neg_imb_price"])

    metrics = {
        "santral": "Susurluk (RB / Rüzgar sütunu)",
        "satir_sayisi": int(len(df_raw)),
        "test_satir_sayisi": int(len(test)),
        "mae_ridge_mwh": round(float(mean_absolute_error(test["wind_mwh"], pred_ridge)), 3),
        "mae_hgb_mwh": round(float(mean_absolute_error(test["wind_mwh"], pred_hgb)), 3),
        "mae_ensemble_mwh": round(float(mean_absolute_error(test["wind_mwh"], pred_ens)), 3),
        "rmse_ensemble_mwh": round(float(np.sqrt(mean_squared_error(test["wind_mwh"], pred_ens))), 3),
        "baz1_net_tl": round(float(test["net_pers"].sum()), 2),
        "baz2_net_tl": round(float(test["net_raw"].sum()), 2),
        "onerilen_net_tl": round(float(test["net_risk"].sum()), 2),
    }

    with open("metrics_susurluk_2025.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print("Metrikler kaydedildi: metrics_susurluk_2025.json")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Grafik 1: Aylık Net Gelir Karşılaştırması
    test["ym"] = test["datetime"].dt.to_period("M").astype(str)
    monthly = test.groupby("ym")[["net_pers", "net_raw", "net_risk"]].sum() / 1e6
    monthly.plot(kind="bar", figsize=(9, 4.5))
    plt.title("Susurluk — Test Dönemi Aylık Net Gelir Karşılaştırması (Milyon TL)")
    plt.ylabel("Net Gelir (Milyon TL)")
    plt.xlabel("Ay")
    plt.legend(["Persistence", "Ham Tahmin", "Önerilen"])
    plt.tight_layout()
    plt.savefig("net_gelir_karsilastirma.png", dpi=150)
    plt.close()

    # Grafik 2: 7 Günlük Tahmin ve Teklif Profili
    sample = test.iloc[:168]
    plt.figure(figsize=(10, 4))
    plt.plot(sample["datetime"], sample["wind_mwh"], label="Gerçekleşen Rüzgar (MWh)")
    plt.plot(sample["datetime"], sample["bid_raw"], "--", label="Tahmin (MWh)")
    plt.plot(sample["datetime"], sample["bid_risk"], ":", label="Önerilen Teklif (MWh)")
    plt.title("Susurluk — 7 Günlük Tahmin ve Teklif Profili (Test Başlangıcı)")
    plt.ylabel("MWh")
    plt.legend()
    plt.tight_layout()
    plt.savefig("tahmin_teklif_ornek.png", dpi=150)
    plt.close()
    print("Grafikler kaydedildi: net_gelir_karsilastirma.png, tahmin_teklif_ornek.png")

if __name__ == "__main__":
    main()
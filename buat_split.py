# F1: split holdout 242 latih / 60 holdout.
# Stratifikasi: kuantil jumlah segmen per gambar x ada/tidaknya Gama (category_id 3).
# Pasangan duplikat dipaksa ke sisi train agar selalu berada di sisi yang sama.

import json
import os
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------- Pengaturan ----------------
SEED = 42
JUMLAH_HOLDOUT = 60
JUMLAH_KUANTIL = 4                     # jumlah bin kuantil untuk jumlah segmen
KELAS_GAMA = 3
NAMA_KELAS = {1: "Alfa", 2: "Beta", 3: "Gama", 4: "Delta"}

FOLDER_INI = os.path.dirname(os.path.abspath(__file__))
PATH_ANOTASI = os.path.join(FOLDER_INI, "..", "dataset", "train", "annotation.csv")
PATH_HASIL = os.path.join(FOLDER_INI, "split_holdout.csv")

PASANGAN_DUPLIKAT = [
    "train_6f257d1254bcedbe8be48ed35395275e4f03576517a14ec52da2b18af1764043",
    "train_9db8837b531d2e25271e42a46b11b92d15b78734d60beeb37c615105ea111df5",
]


def atur_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def baca_ringkasan(path):
    """Satu baris per gambar: jumlah segmen total dan per kelas."""
    df = pd.read_csv(path)
    baris = []
    for image_id, teks in zip(df["image_id"], df["segments"]):
        kelas = [s["category_id"] for s in json.loads(teks)]
        info = {"image_id": image_id, "n_segmen": len(kelas)}
        for k in NAMA_KELAS:
            info[f"n_{k}"] = kelas.count(k)
        baris.append(info)
    return pd.DataFrame(baris)


def buat_split(ringkasan):
    ringkasan = ringkasan.copy()
    ringkasan["bin_segmen"] = pd.qcut(ringkasan["n_segmen"], JUMLAH_KUANTIL, labels=False, duplicates="drop")
    ringkasan["ada_gama"] = (ringkasan[f"n_{KELAS_GAMA}"] > 0).astype(int)
    ringkasan["strata"] = ringkasan["bin_segmen"].astype(str) + "_" + ringkasan["ada_gama"].astype(str)

    # Duplikat dikeluarkan dari pengundian lalu dimasukkan ke train bersama-sama.
    adalah_dup = ringkasan["image_id"].isin(PASANGAN_DUPLIKAT)
    sisa = ringkasan[~adalah_dup]
    id_train, id_holdout = train_test_split(
        sisa["image_id"], test_size=JUMLAH_HOLDOUT, stratify=sisa["strata"], random_state=SEED
    )
    ringkasan["split"] = "train"
    ringkasan.loc[ringkasan["image_id"].isin(set(id_holdout)), "split"] = "holdout"
    return ringkasan


def cetak_laporan(ringkasan):
    print("Jumlah gambar per sisi:")
    print(ringkasan["split"].value_counts().to_string(), "\n")

    kolom_kelas = [f"n_{k}" for k in NAMA_KELAS]
    per_kelas = ringkasan.groupby("split")[kolom_kelas].sum()
    per_kelas.columns = [NAMA_KELAS[k] for k in NAMA_KELAS]
    print("Jumlah segmen per kelas per sisi:")
    print(per_kelas.to_string(), "\n")

    print("Segmen per gambar per sisi:")
    print(ringkasan.groupby("split")["n_segmen"].agg(["mean", "median"]).round(2).to_string(), "\n")

    print("Gambar dengan Gama per sisi:")
    print(ringkasan.groupby("split")["ada_gama"].agg(["sum", "mean"]).round(3).to_string(), "\n")

    sisi_dup = ringkasan.set_index("image_id").loc[PASANGAN_DUPLIKAT, "split"]
    print("Pasangan duplikat:")
    print(sisi_dup.to_string())
    print("Satu sisi:", sisi_dup.nunique() == 1)


if __name__ == "__main__":
    import sys, sklearn
    print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | sklearn {sklearn.__version__}\n")
    atur_seed()
    ringkasan = baca_ringkasan(PATH_ANOTASI)
    assert all(i in set(ringkasan["image_id"]) for i in PASANGAN_DUPLIKAT), "id duplikat tidak ditemukan"

    ringkasan = buat_split(ringkasan)
    assert (ringkasan["split"] == "holdout").sum() == JUMLAH_HOLDOUT

    ringkasan[["image_id", "split"]].to_csv(PATH_HASIL, index=False)
    print(f"Disimpan: {os.path.normpath(PATH_HASIL)}\n")
    cetak_laporan(ringkasan)

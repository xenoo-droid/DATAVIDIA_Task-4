import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import PIL

cv2.setNumThreads(1)

SEED = 42
MODEL_ID = "facebook/mask2former-swin-base-coco-panoptic"
MODEL_SOURCE_URL = "https://huggingface.co/facebook/mask2former-swin-base-coco-panoptic"
MODEL_REPO_URL = "https://github.com/facebookresearch/Mask2Former"
MODEL_LICENSE = "Repo MIT, HF model card other"

NUM_LABELS = 4
NUM_QUERIES = 300
ID2LABEL = {0: "Alfa", 1: "Beta", 2: "Gama", 3: "Delta"}
LABEL2ID = {"Alfa": 0, "Beta": 1, "Gama": 2, "Delta": 3}

CROP_SIZE = 1024
CROP_SIZE_FALLBACK = 896
TRAIN_SCALE_RANGE = (1024, 2048)
INFER_SCALES = (2048,)
MIN_SHORT_SIDE_WIDE = 768
WIDE_ASPECT_THRESH = 2.2
MAKS_PIKSEL_KANDIDAT = 1500000000
UKURAN_CHUNK_UPSAMPLE = 8

BATCH_PER_GPU = 1
GRAD_ACCUM = 4
LR_HEAD = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 0.05
WARMUP_STEPS = 500
TOTAL_STEPS = 10000
EVAL_EVERY = 1000
SAVE_STATE_EVERY = 250
MAX_GRAD_NORM = 1.0
EMA_DECAY = 0.9995
GRADSCALER_INIT = 16384.0

BATAS_DETIK_SESI = 36000
JUMLAH_SESI = 2
CADANGAN_DETIK = 900
FAKTOR_AMAN_STEP = 0.95
STEP_KALIBRASI_MULAI = 10
STEP_KALIBRASI_AKHIR = 30
LOG_SETIAP = 50

SISI_CACHE = 2048
AMBANG_DEFAULT = {
    "ambang_skor": {"1": 0.5, "2": 0.35, "3": 0.4, "4": 0.3},
    "ambang_sisa": 0.45,
    "luas_minimum": {"1": 100, "2": 16, "3": 16, "4": 12},
}

OBJECT_CENTRIC_PROB = 0.5
FLIP_PROB = 0.5
PANORAMA_CROP_PROB = 0.05
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def atur_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def worker_init_fn(worker_id):
    import torch
    worker_seed = int(torch.initial_seed() % (2 ** 32))
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def buat_generator(seed=SEED):
    import torch
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def _cari_file_rel(akar_list, nama_file):
    skip = {".git", "images", "__pycache__", ".ipynb_checkpoints", "cache_b"}
    for akar in akar_list:
        akar_p = Path(akar)
        if not akar_p.exists():
            continue
        for root, dirs, files in os.walk(akar_p):
            dirs[:] = sorted(d for d in dirs if d not in skip)
            if nama_file in files:
                return Path(root) / nama_file
    return None


def _cari_test_images(sample_sub):
    if sample_sub is None:
        return None
    induk = sample_sub.parent
    for rel in (("test", "images"), ("test", "test", "images")):
        kandidat = induk.joinpath(*rel)
        if kandidat.exists():
            return kandidat
    d_test = induk / "test"
    if d_test.exists():
        for root, dirs, _ in os.walk(d_test):
            if "images" in dirs:
                return Path(root) / "images"
    return None


def cari_direktori():
    kaggle_input = Path("/kaggle/input")
    is_kaggle = kaggle_input.exists()
    if is_kaggle:
        akar_list = [kaggle_input, Path(os.getcwd())]
        repo_dir = Path(os.getcwd())
        output_dir = Path("/kaggle/working/output_b")
        cache_dir = Path("/tmp/cache_b")
    else:
        seno_dir = Path(__file__).resolve().parent
        repo_dir = seno_dir.parent
        task4_dir = repo_dir.parent
        akar_list = [task4_dir, repo_dir]
        output_dir = task4_dir / "output_b"
        cache_dir = task4_dir / "cache_b"

    train_ann = _cari_file_rel(akar_list, "annotation.csv")
    if train_ann is None:
        raise FileNotFoundError("File annotation.csv tidak ditemukan")
    train_images = train_ann.parent / "images"
    if not train_images.exists():
        raise FileNotFoundError(f"Folder train images tidak ditemukan di {train_images}")

    sample_sub = _cari_file_rel(akar_list, "sample_submission.csv")
    test_images = _cari_test_images(sample_sub)
    if test_images is None:
        test_images = train_ann.parent.parent / "test" / "images"
    dataset_dir = sample_sub.parent if sample_sub is not None else train_ann.parent.parent

    val_ann = _cari_file_rel(akar_list, "annotation_val.csv")
    if val_ann is not None:
        val_dir = val_ann.parent
        val_images = val_dir / "images"
    else:
        val_dir = Path(os.getcwd()) / "val_mirip_uji"
        val_images = val_dir / "images"

    korupsi_file = _cari_file_rel(akar_list, "korupsi.py")
    if korupsi_file is not None:
        fondasi_dir = korupsi_file.parent
    elif val_ann is not None:
        fondasi_dir = val_dir.parent
    elif is_kaggle:
        fondasi_dir = Path(os.getcwd())
    else:
        raise FileNotFoundError("Direktori fondasi korupsi.py tidak ditemukan")

    split_akar = akar_list if is_kaggle else [repo_dir] + akar_list
    split_csv = _cari_file_rel(split_akar, "split_holdout.csv")
    if split_csv is None:
        split_csv = Path(os.getcwd()) / "split_holdout.csv"

    return {
        "dataset_dir": str(dataset_dir),
        "fondasi_dir": str(fondasi_dir),
        "repo_dir": str(repo_dir),
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir),
        "train_images": str(train_images),
        "train_ann": str(train_ann),
        "test_images": str(test_images),
        "sample_sub": str(sample_sub) if sample_sub is not None else str(dataset_dir / "sample_submission.csv"),
        "split_csv": str(split_csv),
        "val_dir": str(val_dir),
        "val_images": str(val_images),
        "val_ann": str(val_ann) if val_ann is not None else str(val_dir / "annotation_val.csv"),
    }


def siapkan_impor(paths):
    for key in ("repo_dir", "fondasi_dir"):
        p = paths.get(key)
        if p and p not in sys.path:
            sys.path.append(p)
    cwd = os.getcwd()
    if cwd in sys.path:
        sys.path.remove(cwd)
    sys.path.insert(0, cwd)


def catat_versi(path_json=None):
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "seed": SEED,
        "model_id": MODEL_ID,
        "model_source_url": MODEL_SOURCE_URL,
        "model_repo_url": MODEL_REPO_URL,
        "model_license": MODEL_LICENSE,
        "num_labels": NUM_LABELS,
        "num_queries": NUM_QUERIES,
        "modifikasi": "Warm-start queries_embedder dan queries_features dari 100 ke 300 query, class_predictor ke 4 kelas + no-object",
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["torch"] = None
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None
    if path_json is not None:
        os.makedirs(os.path.dirname(os.path.abspath(path_json)), exist_ok=True)
        with open(path_json, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    return info

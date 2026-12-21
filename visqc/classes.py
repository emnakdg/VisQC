"""NEU-DET hata sınıfları ve Türkçe adları."""

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# Birleşik modelde Severstal hataları tek sınıftır (kaynak etiketleri NEU sınıflarıyla eşleşmez)
SEVERSTAL_CLASS = "severstal_defect"

TR_NAMES = {
    "crazing": "Çatlak ağı",
    "inclusion": "Kalıntı",
    "patches": "Yama",
    "pitted_surface": "Oyuklu yüzey",
    "rolled-in_scale": "Haddeleme izi",
    "scratches": "Çizik",
    SEVERSTAL_CLASS: "Diğer yüzey hatası",
}

_ALIASES = {
    "rolled_in_scale": "rolled-in_scale",
    "rolledinscale": "rolled-in_scale",
    "rolled-in-scale": "rolled-in_scale",
    "pitted": "pitted_surface",
    "pitted-surface": "pitted_surface",
    "scratch": "scratches",
    "patch": "patches",
}


def normalize_class(name: str) -> str:
    """XML veya dosya adındaki sınıf yazımını standart ada çevirir."""
    key = name.strip().lower().replace(" ", "_")
    key = _ALIASES.get(key, key)
    if key not in NEU_CLASSES:
        raise ValueError(f"Bilinmeyen sınıf adı: {name!r}")
    return key


def class_from_filename(stem: str) -> str:
    """'rolled-in_scale_12' gibi bir dosya adından sınıfı çıkarır."""
    base = stem.rsplit("_", 1)[0]
    return normalize_class(base)

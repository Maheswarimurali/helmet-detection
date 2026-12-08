import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

RAW_DIR = Path("raw_data")
OUT_DIR = Path("dataset")
CLASS_MAP = {"helmet": 0, "head": 1}   # 'head' = no helmet; 'person' is ignored
CLASS_NAMES = ["helmet", "no_helmet"]
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42


def xml_to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_MAP:
            continue
        box = obj.find("bndbox")
        xmin, ymin = float(box.find("xmin").text), float(box.find("ymin").text)
        xmax, ymax = float(box.find("xmax").text), float(box.find("ymax").text)
        xc = (xmin + xmax) / 2 / w
        yc = (ymin + ymax) / 2 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"{CLASS_MAP[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    samples = []
    for xml_path in sorted((RAW_DIR / "annotations").glob("*.xml")):
        img_path = RAW_DIR / "images" / (xml_path.stem + ".png")
        if not img_path.exists():
            continue
        labels = xml_to_yolo(xml_path)
        if labels:                       # keep only images with helmet/head boxes
            samples.append((img_path, labels))

    random.seed(SEED)
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    parts = {
        "train": samples[:n_train],
        "val": samples[n_train:n_train + n_val],
        "test": samples[n_train + n_val:],
    }

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split, items in parts.items():
        (OUT_DIR / "images" / split).mkdir(parents=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True)
        for img_path, labels in items:
            shutil.copy(img_path, OUT_DIR / "images" / split / img_path.name)
            (OUT_DIR / "labels" / split / (img_path.stem + ".txt")).write_text("\n".join(labels))
        print(f"{split}: {len(items)} images")

    yaml_text = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    Path("data.yaml").write_text(yaml_text)
    print("Wrote data.yaml")


if __name__ == "__main__":
    main()
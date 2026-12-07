"""Check the actual bundled dataset and isolate the UI import from project files."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import dataset_manager
import datasets


def test_bundled_archive_is_labeled_and_has_disjoint_splits():
    with ZipFile(datasets.SMALL_OBJECTS_ARCHIVE) as bundle:
        assert bundle.testzip() is None
        credits = json.loads(bundle.read("photo-credits.json"))
        assert Counter(row["split"] for row in credits) == {"train": 44, "val": 14, "test": 14}
        assert len({row["image_digest"] for row in credits}) == 72
        assert len({row["key"] for row in credits}) == 72
        names = json.loads(bundle.read("data.yaml"))["names"]
        assert names == datasets.SMALL_OBJECTS_CLASSES
        for row in credits:
            split, key = row["split"], row["key"]
            assert row["source"] and row["license"]
            image = bundle.read(f"images/{split}/{key}.jpg")
            assert sha256(image).hexdigest() == row["image_digest"]
            for line in bundle.read(f"labels/{split}/{key}.txt").decode().splitlines():
                cls, x, y, w, h = map(float, line.split())
                assert cls.is_integer() and 0 <= cls < 4
                assert 0 < w <= 1 and 0 < h <= 1
                assert -1e-7 <= x - w / 2 < x + w / 2 <= 1 + 1e-7
                assert -1e-7 <= y - h / 2 < y + h / 2 <= 1 + 1e-7


def test_only_train_imports_and_existing_class_ids_are_preserved(tmp_path, monkeypatch):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    monkeypatch.setattr(dataset_manager, "IMG_ALL", images)
    monkeypatch.setattr(dataset_manager, "LBL_ALL", labels)
    monkeypatch.setattr(dataset_manager, "ensure_dirs", lambda: None)
    existing = ["person", "cell phone"]
    monkeypatch.setattr(dataset_manager, "get_classes", lambda: existing.copy())
    monkeypatch.setattr(dataset_manager, "set_classes", lambda names: existing.__setitem__(slice(None), names))
    assert datasets._import_small_objects(lambda _: None) == 44
    assert existing == ["person", "cell phone", "pen", "comb", "phone case"]
    with ZipFile(datasets.SMALL_OBJECTS_ARCHIVE) as bundle:
        credits = json.loads(bundle.read("photo-credits.json"))
        expected = {f"small-{row['key']}" for row in credits if row["split"] == "train"}
        assert {p.stem for p in images.glob("*.jpg")} == expected
        assert {p.stem for p in labels.glob("*.txt")} == expected
        ids = {int(line.split()[0]) for p in labels.glob("*.txt") for line in p.read_text().splitlines()}
        assert ids == {1, 2, 3, 4}

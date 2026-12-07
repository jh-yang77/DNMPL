"""Check portable checkpoint-aligned split metadata without loading images."""
import collections
import hashlib
import json
import pickle
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "splits/imagenet_1k_16shot"
    manifest = json.loads((root / "provenance.json").read_text())
    for seed in (1, 2, 3):
        payload = (root / f"shot_16-seed_{seed}.pkl").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == manifest[str(seed)]["portable_sha256"]
        data = pickle.loads(payload)
        assert set(data) == {"train"}
        records = data["train"]
        assert len(records) == 16000
        counts = collections.Counter(record["label"] for record in records)
        assert len(counts) == 1000 and set(counts.values()) == {16}
        paths = [record["impath"] for record in records]
        assert len(set(paths)) == 16000
        assert all(p.startswith("train/") and ".." not in Path(p).parts for p in paths)
    print("Three checkpoint-aligned portable splits verified")


if __name__ == "__main__":
    main()

"""ImageNet-1K dataset registration for the 16-shot main experiment."""

import hashlib
import os
import pickle
from collections import OrderedDict

from dassl.data.datasets import DATASET_REGISTRY, Datum, DatasetBase
from dassl.utils import listdir_nohidden, mkdir_if_missing


SPLIT_SHA256 = {
    1: "d5821924b4bc42ef55006076a8e7313cb699cdb1cd1e4442ffb1864eceb22bbb",
    2: "3b2c63404eb72116c73d3620956cf1765a313f39aeb6cd836530efb21670e32f",
    3: "c602330d3bec29c39505f02b27de52782c52113dd522cf5210cccdb813bd3592",
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_relative_impaths(items, dataset_dir):
    """Rebase portable few-shot entries onto the user-provided ImageNet root."""
    resolved = []
    for item in items:
        if isinstance(item, dict):
            item = Datum(
                impath=item["impath"],
                label=item["label"],
                domain=item.get("domain", 0),
                classname=item.get("classname", ""),
            )
        impath = item.impath
        if os.path.isabs(impath):
            resolved.append(item)
            continue

        relative = os.path.normpath(impath)
        if relative == ".." or relative.startswith(".." + os.sep):
            raise ValueError(f"few-shot split escapes the ImageNet root: {impath}")
        resolved.append(
            Datum(
                impath=os.path.join(dataset_dir, relative),
                label=item.label,
                domain=item.domain,
                classname=item.classname,
            )
        )
    return resolved


@DATASET_REGISTRY.register()
class ImageNet(DatasetBase):
    """Full ImageNet-1K label space with portable few-shot split support."""

    dataset_dir = "imagenet"

    def __init__(self, cfg):
        root = os.path.abspath(os.path.expanduser(cfg.DATASET.ROOT))
        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.preprocessed = os.path.join(self.dataset_dir, "preprocessed.pkl")
        self.split_fewshot_dir = os.path.join(self.dataset_dir, "split_fewshot")
        mkdir_if_missing(self.split_fewshot_dir)

        if os.path.exists(self.preprocessed):
            with open(self.preprocessed, "rb") as handle:
                preprocessed = pickle.load(handle)
            train = preprocessed["train"]
            test = preprocessed["test"]
        else:
            classnames = self.read_classnames(
                os.path.join(self.dataset_dir, "classnames.txt")
            )
            train = self.read_data(classnames, "train")
            test = self.read_data(classnames, "val")
            with open(self.preprocessed, "wb") as handle:
                pickle.dump(
                    {"train": train, "test": test},
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

        num_shots = cfg.DATASET.NUM_SHOTS
        if num_shots >= 1:
            split_path = os.path.join(
                self.split_fewshot_dir,
                f"shot_{num_shots}-seed_{cfg.SEED}.pkl",
            )
            if not os.path.exists(split_path):
                raise FileNotFoundError(
                    f"Missing fixed few-shot split: {split_path}. "
                    "Install the supplied split files before running."
                )
            if cfg.SEED not in SPLIT_SHA256 or _sha256(split_path) != SPLIT_SHA256[cfg.SEED]:
                raise ValueError(
                    f"The split for seed {cfg.SEED} does not match the supplied main split"
                )
            print(f"Loading preprocessed few-shot data from {split_path}")
            with open(split_path, "rb") as handle:
                data = pickle.load(handle)
            train = _resolve_relative_impaths(data["train"], self.dataset_dir)

        if cfg.DATASET.SUBSAMPLE_CLASSES != "all":
            raise ValueError("This release supports the full ImageNet-1K label space only")

        super().__init__(train_x=train, val=test, test=test)

    @staticmethod
    def read_classnames(text_file):
        classnames = OrderedDict()
        with open(text_file, "r") as handle:
            for line in handle:
                fields = line.strip().split(" ")
                classnames[fields[0]] = " ".join(fields[1:])
        return classnames

    def read_data(self, classnames, split_dir):
        split_dir = os.path.join(self.dataset_dir, split_dir)
        folders = sorted(entry.name for entry in os.scandir(split_dir) if entry.is_dir())
        items = []
        for label, folder in enumerate(folders):
            class_dir = os.path.join(split_dir, folder)
            classname = classnames[folder]
            for image_name in listdir_nohidden(class_dir):
                items.append(
                    Datum(
                        impath=os.path.join(class_dir, image_name),
                        label=label,
                        classname=classname,
                    )
                )
        return items

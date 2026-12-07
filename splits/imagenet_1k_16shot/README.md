# ImageNet-1K 16-shot splits

These are the three seed-specific split files used by the primary experiment.
Each file contains 16 examples per class for all 1,000 ImageNet classes. Image
paths are stored relative to the ImageNet root to remove machine-specific
information; the selected filenames, labels, domains, and class names are
unchanged.

The PKLs contain plain dictionaries rather than pickled Dassl objects.
The top-level train list contains impath, label, domain, and classname
fields; the dataset loader accepts this portable format.
The provenance.json manifest records the verified original split hash and
the exported hash. Each split preserves the original training sample selection.
No validation records are included.

Copy the files to `<DATA_ROOT>/imagenet/split_fewshot/` before training. Run
`sha256sum -c SHA256SUMS` from this directory to verify the files.

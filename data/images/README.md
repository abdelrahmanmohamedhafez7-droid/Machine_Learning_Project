# Oxford-IIIT Pet Dataset

Official source: https://www.robots.ox.ac.uk/~vgg/data/pets/; Parkhi et al., *Cats and Dogs*, CVPR 2012. Contract identifies dataset license as CC BY-SA 4.0; consult the source and upstream notices and verify rights before redistribution. Images originate from the web: do not assume that all underlying photographs have an unrestricted individual license. Keep attribution and applicable license notices with any separate submission. Raw archives and extracted data are not committed.

On a machine with access to the Oxford host, from the repository root:

```sh
python -m src.image_classification download
python -m src.image_classification verify
python -m src.image_classification train
```

The downloader uses only official `images.tar.gz` and `annotations.tar.gz`, prints SHA-256 digests and rejects tar traversal, symlinks and special files. Remove an incomplete or stale archive in `data/images/raw/` to download afresh. Training additionally downloads ImageNet weights through TensorFlow; inference never downloads anything. Files are decoded as JPEG, checked for corruption and deduplicated by SHA-256 of decoded RGB pixels and dimensions; this catches exact decoded pixel duplicates, not near duplicates or all differently compressed versions. Test takes precedence over trainval. Conflicting duplicate labels abort. Official annotation species 1 = Cat and 2 = Dog, never inferred from filename. Trainval is stratified 80/20 with seed 42; test remains the official held-out partition. Dataset counts, exclusions and image-level provenance are generated in `reports/images/dataset.json` by training. No counts are claimed before actual acquisition.

# Lab 1 · Image Retrieval with VGG16-GeM

The lab uses the original SfM-120k VGG16-GeM checkpoint to extract normalized 512-dimensional descriptors. It prepares 7,200 COIL-100 images, with 100 queries and 7,100 gallery images. Each query is ranked against the gallery and evaluated by object identity. The implementation and pretrained model are credited to Radenović, Tolias, and Chum. [Original model and code](https://github.com/filipradenovic/cnnimageretrieval-pytorch) · [Upstream MIT license](LICENSE)

Follow the [root setup commands](../README.md) with 64-bit Python 3.12.10. Install Tkinter with Python for the individual image preview.

## Manual resource preparation

- For the dataset, download [COIL-100](https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip). Save the intact archive as `data/coil-100.zip` in this lab, then rerun `python -B -m scripts.prepare_dataset` with the Lab 1 environment.
- For the checkpoint, download the [SfM-120k VGG16-GeM weights](https://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/retrieval-SfM-120k/retrievalSfM120k-vgg16-gem-b4dcdc6.pth) in Chrome and save them as `checkpoints/retrievalSfM120k-vgg16-gem-b4dcdc6.pth`. Rerun `python -B -m scripts.download_resources checkpoint` with the same environment before extracting features.

The scripts verify the files by size and SHA-256. Feature extraction writes `features/coil100_vgg16_gem.npz` and took about ten minutes in the recorded setup.

## Recorded results

The 100-query run achieved mean P@5 of **0.992** with 496 relevant images among the 500 retrieved. The individual-image mode opens the Top-5 preview and saves the result. [Evaluation](results/evaluation.csv) · [Rankings](results/top5.csv) · [Batch figures](results/figures/) · [Individual retrieval figure](results/individual_retrieval.png)

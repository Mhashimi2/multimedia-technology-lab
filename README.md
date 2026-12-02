# Multimedia Technology Lab

Three CPU-based labs use pretrained vision models to retrieve related images, find matching video clips, and produce a short video summary. A local Flask dashboard brings the three workflows together.

| Lab | Method and data | Output |
| --- | --- | --- |
| 1 · Image retrieval | VGG16 with generalized mean (GeM) pooling and the SfM-120k checkpoint in PyTorch. Ranks 7,100 COIL-100 gallery images by similarity between normalized 512-dimensional descriptors. | Top-5 images with similarity scores and a precision-at-five evaluation across 100 queries. |
| 2 · Video retrieval | Original TensorFlow 1.15 ViSiL with ResNet-50 regional descriptors, PCA, attention, regional Chamfer similarity, and a temporal CNN. Tests 10 queries against 30 TVSum50 clips. | Top-3 clips with similarity scores, regional frame-similarity heatmaps, and hit-rate evaluation. |
| 3 · Video summarization | DSNet Anchor-Free with the TVSum fold-0 checkpoint and matching precomputed GoogLeNet features. Selects chronological segments under a 15% frame budget. | Silent MP4, importance timeline, representative frames, and selected-segment timings. |

The dashboard accepts drag-and-drop uploads and prepared samples, shows job progress, and supports cancellation. Flask runs each worker in its own environment. Lab 3 accepts the registered TVSum source `AwmHb44_ouw.mp4` because its precomputed features are aligned to that video.

## Project Report

The final report contains the experimental protocols, figures, tables, and analysis. [Multimedia Technology Final Report (PDF)](Final%20Report/Multimedia_Technology_Final_Report.pdf)

## Repository layout

```text
app.py                        Flask entry point
files/                        Template, CSS, JavaScript, worker, and web requirements
Multimedia_Lab1/              VGG16-GeM scripts, requirements, and results
Multimedia_Lab2/              ViSiL scripts, retrieval protocol, requirements, and results
Multimedia_Lab3/              DSNet scripts, requirements, and results
Final Report/                 Final PDF report
screenshots/                  Dashboard and lab result captures
```

## Setup on Windows x64

Install Python 3.12.10 for Labs 1 and 3 and Flask, and Python 3.7.9 for Lab 2. Run these commands in PowerShell from the repository root. Confirm both exact patch versions before creating the environments. Use the matching Python executable if the launcher resolves to another installation. [Python 3.12.10](https://www.python.org/downloads/release/python-31210/) · [Python 3.7.9](https://www.python.org/downloads/release/python-379/)

```powershell
py -3.12 --version
py -3.7 --version

py -3.12 -m venv .\files\.venv-web
py -3.12 -m venv .\files\.venv-lab1
py -3.7 -m venv .\files\.venv-lab2
py -3.12 -m venv .\files\.venv-lab3

.\files\.venv-web\Scripts\python.exe -m pip install -r .\files\requirements.txt
.\files\.venv-lab1\Scripts\python.exe -m pip install -r .\Multimedia_Lab1\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\files\.venv-lab2\Scripts\python.exe -m pip install -r .\Multimedia_Lab2\requirements.txt
.\files\.venv-lab3\Scripts\python.exe -m pip install -r .\Multimedia_Lab3\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Prepare each lab's data and model resources below before running its CLI or dashboard tab. The preparation scripts verify published inputs by size and SHA-256. The run commands write to the lab's `results/` folder.

### Lab 1 · COIL-100 and VGG16-GeM

```powershell
Push-Location .\Multimedia_Lab1
..\files\.venv-lab1\Scripts\python.exe -B -m scripts.prepare_dataset
..\files\.venv-lab1\Scripts\python.exe -B -m scripts.download_resources checkpoint
..\files\.venv-lab1\Scripts\python.exe -B -m scripts.extract_features --batch-size 32
..\files\.venv-lab1\Scripts\python.exe -B image_retrieval_lab1_final.py
..\files\.venv-lab1\Scripts\python.exe -B image_retrieval_lab1_final.py --image data/coil-100/obj1__5.png
Pop-Location
```

If the checkpoint download fails, download it in Chrome. Create `Multimedia_Lab1/checkpoints/` and save it there as `retrievalSfM120k-vgg16-gem-b4dcdc6.pth`. Rerun `scripts.download_resources checkpoint` with the Lab 1 interpreter to verify the file before extracting features. [Original VGG16-GeM checkpoint](https://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/retrieval-SfM-120k/retrievalSfM120k-vgg16-gem-b4dcdc6.pth) · [Manual COIL-100 fallback](Multimedia_Lab1/README.md)

### Lab 2 · TVSum50 and ViSiL

Choose the authors' **TF** download in the release discussion and save `ckpt.zip` as `Multimedia_Lab2/resources/downloads/visil-tensorflow-ckpt.zip`. The archive includes the TensorFlow checkpoint and PCA parameters. Keep it zipped. Setup verifies its 358,889,272-byte size and pinned SHA-256 before extraction. [Author-posted ViSiL archive](https://github.com/MKLab-ITI/visil/issues/24) · [Expected checksum](Multimedia_Lab2/README.md#manual-download-fallback)

```powershell
Push-Location .\Multimedia_Lab2
..\files\.venv-lab2\Scripts\python.exe -B -m scripts.prepare_dataset
..\files\.venv-lab2\Scripts\python.exe -B -m scripts.verify_visil --offline
..\files\.venv-lab2\Scripts\python.exe -B -m scripts.extract_features
..\files\.venv-lab2\Scripts\python.exe -B video_retrieval_lab2_final.py --benchmark
..\files\.venv-lab2\Scripts\python.exe -B video_retrieval_lab2_final.py --query data/clips/queries/Q01.mp4
Pop-Location
```

The dataset command prepares TVSum50 and the query and gallery clips recorded in the retrieval protocol. The Lab 2 notes give the archive checksums and offline import commands. [Retrieval protocol](Multimedia_Lab2/protocol/segments.csv) · [Lab 2 notes](Multimedia_Lab2/README.md)

### Lab 3 · TVSum50 and DSNet Anchor-Free

Lab 3 can reuse the TVSum archive saved by Lab 2. For standalone setup, omit `--archive` and its path to use the official TVSum download. Dataset preparation also obtains the aligned HDF5 features. The checkpoint command prepares the authors' fold-0 weights.

```powershell
Push-Location .\Multimedia_Lab3
..\files\.venv-lab3\Scripts\python.exe -B -m scripts.prepare_resources dataset --archive ..\Multimedia_Lab2\resources\downloads\tvsum50_ver_1_1.tgz
..\files\.venv-lab3\Scripts\python.exe -B -m scripts.prepare_resources checkpoint
..\files\.venv-lab3\Scripts\python.exe -B -m scripts.verify_step1
..\files\.venv-lab3\Scripts\python.exe -B video_summarization_lab3_final.py --no-open
Pop-Location
```

The final command generates the local, Git-ignored `Multimedia_Lab3/results/step2/summary.mp4`. The saved verification records Python 3.12.14 for the original Lab 3 run. [Lab 3 notes and offline import commands](Multimedia_Lab3/README.md)

## Start the Flask dashboard

From the root, run the command below and open the dashboard after Flask starts. Use Ctrl+C in PowerShell to stop the development server. [Open the local dashboard](http://127.0.0.1:5000/)

```powershell
.\files\.venv-web\Scripts\python.exe -B app.py
```

The app detects the `files/.venv-lab*` environments or a `.venv` in each lab. For custom locations, set `LAB1_PYTHON`, `LAB2_PYTHON`, or `LAB3_PYTHON`. The video labs use FFmpeg supplied by `imageio-ffmpeg` by default. Override the executable with `LAB2_FFMPEG` or `LAB3_FFMPEG` if needed.

## Verified experimental results

| Lab | Recorded result | Evidence |
| --- | --- | --- |
| 1 | Mean P@5 of **0.992** with 496 relevant results among 500 retrieved items. | [Evaluation CSV](Multimedia_Lab1/results/evaluation.csv) · [Top-5 ranks](Multimedia_Lab1/results/top5.csv) |
| 2 | **100% Top-3 hit rate** across 10 queries, with all 10 labeled matches ranked first. | [Evaluation CSV](Multimedia_Lab2/results/step3/evaluation.csv) · [Similarity heatmaps](Multimedia_Lab2/results/step3/similarity/) |
| 3 | **52.886 s**, 27 segments, and 1,585 of 10,597 frames retained (**14.9571%**). Mean frame-overlap F1 was **0.6805** across 20 references for the held-out video. | [Metrics](Multimedia_Lab3/results/step2/metrics.json) · [Importance timeline](Multimedia_Lab3/results/step2/importance_timeline.png) · [Segment timings](Multimedia_Lab3/results/step2/selected_segments.csv) |

## Screenshots

![Dashboard with three tabs and the image query panel](screenshots/dashboard.png)

*Dashboard with the three lab tabs and sample input controls.*

![Lab 1 image query and five ranked matches](screenshots/lab1-image-retrieval.png)

*Lab 1 shows the query and the five highest-scoring gallery images.*

![Lab 2 query, three matches, and frame-similarity heatmaps](screenshots/lab2-video-retrieval.png)

*Lab 2 shows the Top-3 videos and their frame-to-frame similarity heatmaps.*

![Lab 3 summary players, importance timeline, and selected segments](screenshots/lab3-video-summarization.png)

*Lab 3 shows the original and summarized videos, timeline, and selected segments.*

![Close-up of the Lab 3 importance timeline and representative frames](screenshots/lab3-timeline-detail.png)

*Detail of the importance timeline and representative summary frames.*

## References and attribution

- Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (ICLR 2015). Radenović, Tolias, and Chum, *Fine-Tuning CNN Image Retrieval with No Human Annotation* (IEEE TPAMI 2019). [VGG paper](https://arxiv.org/abs/1409.1556) · [GeM paper](https://doi.org/10.1109/TPAMI.2018.2846566) · [Original CNN retrieval code](https://github.com/filipradenovic/cnnimageretrieval-pytorch) · [Upstream MIT license](Multimedia_Lab1/LICENSE)
- Nene, Nayar, and Murase, *Columbia Object Image Library (COIL-100)* (1996). The Lab 1 retrieval figures and screenshot reproduce COIL-100 photographs. Columbia documents research access. Its release materials give no explicit public redistribution terms for those photographs. [COIL-100 release](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php) · [Technical report](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nene_TR96_2.pdf)
- Kordopatis-Zilos et al., *ViSiL: Fine-Grained Spatio-Temporal Video Similarity Learning* (ICCV 2019). [Paper](https://arxiv.org/abs/1908.07410) · [Original TensorFlow revision](https://github.com/MKLab-ITI/visil/tree/0971e54fb8325fceb1bc9748ecbfe4c66e5dabd2) · [Apache 2.0 license](Multimedia_Lab2/scripts/visil_tf/LICENSE)
- Zhu et al., *DSNet: A Flexible Detect-to-Summarize Network for Video Summarization* (IEEE TIP 2021). [Paper](https://doi.org/10.1109/TIP.2020.3039886) · [Original DSNet revision](https://github.com/li-plus/DSNet/tree/1804176e2e8b57846beb063667448982273fca89) · [MIT license](Multimedia_Lab3/scripts/vendor/dsnet/LICENSE)
- Song et al., *TVSum: Summarizing Web Videos Using Titles* (CVPR 2015). Lab 2 and Lab 3 figures and screenshots use frames from TVSum50 source videos under CC BY 3.0. [Paper](https://openaccess.thecvf.com/content_cvpr_2015/html/Song_TVSum_Summarizing_Web_2015_CVPR_paper.html) · [TVSum release](https://github.com/yalesong/tvsum) · [Lab 2 video credits](Multimedia_Lab2/README.md#tvsum-video-credits) · [Lab 3 video credit](Multimedia_Lab3/README.md#source-video-and-frame-budget) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

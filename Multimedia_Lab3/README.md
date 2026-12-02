# Lab 3 Video Summarization with DSNet Anchor Free

Follow the [installation and lab commands](../README.md) to reproduce the lab. This page records resource verification, inference, and the evaluation of the exported summary.

## Step 1 Resource verification

The complete TVSum video `AwmHb44_ouw.mp4` decoded to **10,597 frames**, giving a strict budget of **1,589 summary frames**. Its 707 GoogLeNet feature rows match the original frame timeline. The authors’ Anchor-Free TVSum fold 0 checkpoint loaded and ran on all 707 rows with Python 3.12.14 and PyTorch 2.15.0+cpu. The [verification record](results/step1_verification.json) contains the actual output from 29 November 2026.

## Assignment scope

The assignment’s Lab 3 section and lecture slides 13–17 require one complete video, matching preprocessed features and frame metadata, and the original DSNet Anchor-Free model. The later selection stage uses importance × centerness and left/right offsets, followed by the authors’ 0.4 NMS, frame-score reconstruction, segment means, and knapsack under the 15% frame limit. The final demonstration calls for a playable silent MP4 in source order, representative frames, selected-segment timings, an importance-score visualization, and an assessment of retained and missed content. This record covers resource preparation and the forward pass. [Authors’ evaluation code](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/evaluate.py) · [Authors’ summary helper](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/helpers/vsumm_helper.py)

## Source video and frame budget

| Check | Observed result |
| --- | --- |
| TVSum ID and title | `AwmHb44_ouw`, `#1306 How to change tires for off road vehicles [Davidsfarm]` |
| Codec and resolution | H.264, 540 × 360 pixels |
| Frame rate | `30000/1001` fps, about 29.970030 fps |
| Duration | 353.586567 seconds for the video stream. The MP4 container probe reported 05:53.59. |
| Readability and frame count | All 10,597 frames decoded at the stated resolution. MP4 metadata also reported 10,597. |
| Decoded presentation timestamps | First 0.000 s, last 353.553200 s. All timestamps followed the constant-rate frame grid within `1.14e-13` s. |
| Maximum budget | `10_597 * 15 // 100 = 1_589` frames, about 53.019633 s at source fps |

The source bytes match both the teacher-provided copy and the video extracted from the official TVSum v1.1 release. The figures and screenshots show selected frames from the video credited to Davids Farm video archive. The TVSum release identifies its source videos as CC BY 3.0. [TVSum release](https://github.com/yalesong/tvsum) · [Original source video](https://www.youtube.com/watch?v=AwmHb44_ouw) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Features and frame mapping

- **Identity.** The TVSum index lists `AwmHb44_ouw` in data row 1. `/video_1` is the only one of the 50 HDF5 groups with 10,597 frames. A second check read the 20 original TVSum annotation rows for this ID. Each row contained 10,597 frame scores. Evaluating `(mean_annotation[picks] - 1) / 4` agreed with the HDF5 `gtscore` at **707 of 707** samples, with a maximum absolute difference of `2.39e-8` from float32 precision.
- **Features and picks.** `features` is finite `float32` with shape `707 × 1024`. `picks` maps feature row `i` to decoded frame `15 × i`, starting at 0 and ending at 10,590 (353.353 s). The last sampled row spans frames 10,590–10,596 under the authors’ frame mapping.
- **Segments.** The 71 inclusive `change_points` start at `[0, 32]` and end at `[9600, 10596]`. Every start follows the preceding end by one frame. Each entry in `n_frame_per_seg` equals `end - start + 1`, ranges from 21 to 997 frames, and contributes to a total of 10,597. The HDF5 user-summary array has shape `20 × 10597`.

## Checkpoint and evaluation split

The original `splits/tvsum.yml` puts `../datasets/eccv16_dataset_tvsum_google_pool5.h5/video_1` in the evaluation set of fold 0, which holds out 10 videos and trains on 40. I selected the authors’ `pretrain_af_basic/checkpoint/tvsum.yml.0.pt` for that fold and retained the unmodified model files and MIT license at commit `1804176e2e8b57846beb063667448982273fca89`. [Original TVSum split](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/splits/tvsum.yml) · [DSNet release instructions](https://github.com/li-plus/DSNet#pre-trained-models)

## Checkpoint integrity and forward pass

On the CPU, `torch.load(..., map_location="cpu", weights_only=True)` read all 16 finite tensors. `load_state_dict(..., strict=True)` matched all 4,328,324 parameters in the authors’ 8-head attention model with 128 hidden units. The input shape was `1 × 707 × 1024`.

| Model output | Shape | Observed range |
| --- | --- | --- |
| Importance | `707` | 0.179303–0.436775 |
| Centerness | `707` | 0.197514–0.354706 |
| Left/right offsets | `707 × 2` | 7.252574–18.445562 sampled steps |
| Normalized confidence | `707` | 0.347775–0.9999999 |
| Candidate bounds | `707 × 2` | Formula verified for every pair |

The test compared the authors’ `predict()` output against `importance * centerness / (max(importance * centerness) + 1e-8)` and bounds `[i - left, i + right + 1]` in sampled-frame coordinates. The comparison passed. [Original Anchor-Free model](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/anchor_free/dsnet_af.py) · [Original offset conversion](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/anchor_free/anchor_free_helper.py)

## Local resources and provenance

| Verified path in this lab | Bytes | SHA-256 |
| --- | ---: | --- |
| `resources/tvsum/AwmHb44_ouw.mp4` | 19,246,027 | `82ecca1de0363253060bb3c19e2f5dbd4080bfc0cd790db23c3e73ffd76a602f` |
| `resources/tvsum/ydata-tvsum50-info.tsv` | 5,484 | `162e37e5d027d293d5e7877aa0b7fdac417a2e7c077b95a159334717202ea59d` |
| `resources/features/eccv16_dataset_tvsum_google_pool5.h5` | 125,126,256 | `ec9cbcc715887d30ba2ad46764cb810f07eb6d6241e96c0eac5fca51d398228b` |
| `resources/checkpoints/tvsum.yml.0.pt` | 17,315,948 | `78fdfe7e43809dc2f39a927f6797461854ca6f56669c02bfe99789d7d1ca89fc` |

The source video, index and HDF5 came from the teacher’s `Data-20261111T165339Z-1-001.zip`. The video and index also passed extraction and SHA-256 verification against the cached official TVSum v1.1 release. The published DSNet feature ZIP and the class ZIP report the same HDF5 member size and CRC-32 `1e29cece`. The extracted class HDF5 has the same SHA-256 as the independently cached local copy. [TVSum release](https://people.csail.mit.edu/yalesong/tvsum/) · [DSNet feature distribution](https://github.com/li-plus/DSNet#datasets-preparation)

The checkpoint came from a cached local copy of `pretrain_af_basic.zip`. The full archive SHA-256 is `8941bf7973f8f896117947df7f506f1612a7e2da2bceb491f7b53bf959f67866`. The published Dropbox ZIP directory tail and the complete 15,884,034-byte compressed member matched the cache byte for byte. That member’s compressed SHA-256 was `c63445d303e0fdcc0322aa59052bbeb766c19a844954621e49323ffe4a711d1a`. The six retained upstream code, split and license files were also checked against the pinned Git blob hashes. [DSNet authors’ Anchor-Free archive](https://www.dropbox.com/s/2hjngmb0f97nxj0/pretrain_af_basic.zip?dl=1) · [Pinned DSNet source](https://github.com/li-plus/DSNet/tree/1804176e2e8b57846beb063667448982273fca89)

## Setup and automatic downloads

For a standalone Windows x64 setup, select CPython 3.12.10 and run from `Multimedia_Lab3`. The original run recorded 3.12.14.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -B -m scripts.prepare_resources
.\.venv\Scripts\python.exe -B -m scripts.verify_step1
```

Resource preparation uses Python’s standard library. Verification uses NumPy for array checks, h5py for the dataset, headless OpenCV for video decoding, PyYAML for the original split, and CPU PyTorch for inference. The requirements also include Matplotlib for plots and imageio-ffmpeg for video export. [Requirements](requirements.txt) · [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) · [Official weights-only loading documentation](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

`scripts/prepare_resources.py` first verifies any already extracted inputs. For missing inputs, it uses a supplied or staged archive when available, then downloads from the release URLs. A fresh download without local inputs transfers about 1.02 GB across the three official archives. It verifies sizes and the pinned SHA-256 values for all four extracted files before placing them under `resources/`. It also checks the archive SHA-256 for TVSum and the checkpoint ZIP. Files downloaded automatically are temporary. The teacher ZIP and existing copies can be imported in place with `--class-zip` and repeatable `--archive`.

## Manual download fallback

Download the archives needed and put them in `resources/downloads/` under the following filenames. An archive already on disk can also be passed as `--archive "<path to archive>"`.

| Filename | Official download |
| --- | --- |
| `tvsum50_ver_1_1.tgz` | [TVSum v1.1 from MIT CSAIL](https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz) |
| `dsnet_datasets.zip` | [DSNet features on Dropbox](https://www.dropbox.com/s/tdknvkpz1jp6iuz/dsnet_datasets.zip?dl=1) |
| `pretrain_af_basic.zip` | [DSNet Anchor-Free weights on Dropbox](https://www.dropbox.com/s/2hjngmb0f97nxj0/pretrain_af_basic.zip?dl=1) |

```powershell
.\.venv\Scripts\python.exe -B -m scripts.prepare_resources --offline
.\.venv\Scripts\python.exe -B -m scripts.verify_step1
```

The scripts also accept the four extracted files at the exact `resources/` paths in the provenance table. A checksum failure names the file to replace using a verified archive. `--offline` limits preparation to local files.

## Execution record

These commands imported the verified inputs, repeated preparation from the local files, checked package consistency, and saved the forward-pass result. The Lab 3 environment reused package files from the earlier local environment after checking their wheel `RECORD` hashes. PyYAML and the `setuptools` dependency were installed from PyPI. The local environment can run the following commands as shown.

- The initial import and subsequent offline checks exited successfully. `pip check` reported `No broken requirements found.` The verifier exited successfully with `"status": "passed"` on all four integrity checks, full-frame decoding, metadata validation, split membership and model inference. An offline rerun reproduced the saved results apart from elapsed times. The verifier timed the video decode and model calls separately in its JSON. Those measurements exclude environment setup and download probes.
- A separate offline run imported the official TVSum `.tgz` from Lab 2 and the cached checkpoint ZIP into a temporary Lab 3 directory. TVSum’s release stores its video and index inside nested ZIPs. Both matched their pinned digests after extraction. A same-size, one-byte corruption in the temporary video was rejected.
- Live HTTPS probes returned the expected archive lengths and binary headers from MIT CSAIL and Dropbox. A simulated HTTP test exercised the downloader’s mirror fallback, archive validation and cleanup after a bad response. The recorded preparation reused the verified archives on disk.

## Files and attribution

The [vendored DSNet files](scripts/vendor/dsnet/) contain the authors’ four model modules, the official `tvsum.yml` split, and the [MIT license](scripts/vendor/dsnet/LICENSE). Runtime datasets, features, and weights are prepared locally.

- DSNet by Wencheng Zhu, Jiwen Lu, Jiahao Li and Jie Zhou, *IEEE Transactions on Image Processing* (2021). [Paper](https://doi.org/10.1109/TIP.2020.3039886) · [Code and pretrained resources](https://github.com/li-plus/DSNet)
- TVSum by Yale Song, Jordi Vallmitjana, Amanda Stent and Alejandro Jaimes, *CVPR* (2015). [Paper](https://openaccess.thecvf.com/content_cvpr_2015/html/Song_TVSum_Summarizing_Web_2015_CVPR_paper.html) · [Dataset and video attribution](https://github.com/yalesong/tvsum)
- DSNet credits the DR-DSN project for the preprocessed datasets. The feature release credits Ke Zhang and Wei-Lun Chao for GoogLeNet features. [DR-DSN source](https://github.com/KaiyangZhou/pytorch-vsumm-reinforce) · [Zhang et al. (ECCV 2016)](https://doi.org/10.1007/978-3-319-46478-7_47)

## Step 2 Video summarization and evaluation

The run on 29 November 2026 produced a **52.886167-second** summary of `AwmHb44_ouw.mp4`. The model selected 27 of 71 supplied segments and exported **1,585 of 10,597 frames (14.9571%)**. The 1,589-frame budget had four unused frames. The selection came entirely from the original model predictions and the authors’ objective. [Run metrics](results/step2/metrics.json)

### Inference and selection

The fold 0 checkpoint ran on all 707 verified GoogLeNet rows. The authors’ `predict()` combines importance and centerness, normalizes the product by its maximum plus `1e-8`, and converts left/right offsets into sampled-frame boundaries. The evaluation method clips and rounds those boundaries before NMS at 0.4. NMS retained 57 of 707 proposals. [Anchor-Free model](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/anchor_free/dsnet_af.py) · [Authors’ evaluation](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/evaluate.py)

The surviving proposals give each sample its maximum overlapping proposal score. Each sampled score extends to the next pick, and the last extends to the end of the source. The authors’ segment value is `int(1000 * mean_frame_score)`, and the weight is the length in original frames. A NumPy dynamic program solves the same 0/1 objective used by the authors’ legacy OR-Tools binding. An independent calculation over exact used-frame counts confirmed a unique optimum of **22,502**. Float64 multiplication before truncation preserves the legacy NumPy scalar calculation. In this run the legacy and current scalar calculations gave identical values at all 71 segments. [Authors’ summary helper](https://github.com/li-plus/DSNet/blob/1804176e2e8b57846beb063667448982273fca89/src/helpers/vsumm_helper.py) · [Legacy OR-Tools solver](https://github.com/google/or-tools/blob/v8.0/ortools/algorithms/knapsack_solver.cc)

### Video and frame mapping

| Check | Source | Export |
| --- | ---: | ---: |
| Decoded frames | 10,597 | 1,585 |
| Video duration (seconds) | 353.586567 | 52.886167 |
| Resolution | 540 × 360 | 540 × 360 |
| Frame rate | 30000/1001 fps | 30000/1001 fps |
| Audio streams | 1 | 0 |

FFmpeg exported the selected frames in source order to a single H.264 video stream. Its `showinfo` timestamps matched every selected source frame index. The exported count matched both the CSV intervals and the saved frame mask. An independent comparison decoded all 1,585 exported frames alongside their mapped source frames. Lossy compression produced a mean absolute channel error of 1.306 per 255, and the largest per-frame mean was 2.200 per 255. A rerun reproduced the MP4 and prediction archive byte for byte. I observed the `summary` video playing in Windows Media Player with the elapsed timer showing 00:03. [FFmpeg timestamp filter reference](https://ffmpeg.org/ffmpeg-filters.html#showinfo)

### Content assessment

The summary established the off-road tire setup, showed close views of the rim, and retained shots of the inner tube and valve area. Between about 03:43 and 04:31 in the source, it skipped sustained work with the tube and the tire edge. It also omitted the presenter’s closing section after the final selected shot at 05:02.402. The short cuts can make the repair sequence harder to follow. Mean frame-overlap F1 for the 20 TVSum reference summaries was **0.6805**, with a range of **0.5063–0.8217**. [Content assessment](results/step2/content_assessment.md)

### Files for the report

| File in `results/step2/` | Contents |
| --- | --- |
| `summary.mp4` | Playable silent summary generated by the run command |
| [predictions.npz](results/step2/predictions.npz) | Importance, centerness, offsets, confidence, candidate and NMS outputs, reconstructed scores, segment values, selected indices and frame mask, source-frame mapping, and per-annotator F1 |
| [selected_segments.csv](results/step2/selected_segments.csv) | The 27 segment indices, scores, and source and summary start and end times. End indices and times are exclusive. |
| [importance_timeline.png](results/step2/importance_timeline.png) | Reconstructed importance over the full source timeline with selected segments shaded |
| [representative_frames.png](results/step2/representative_frames.png) | Nine decoded export frames with their positions in the summary and source |
| [metrics.json](results/step2/metrics.json) | Counts, durations, quality checks, timing, and the FFmpeg export arguments with portable file paths |
| [content_assessment.md](results/step2/content_assessment.md) · [run.log](results/step2/run.log) | Content review and recorded execution |

### Reproduce Step 2

From the lab folder, use the same Python environment as Step 1. The run generates `results/step2/summary.mp4` and records the metrics and figures. Use `--ffmpeg` to select an FFmpeg executable with H.264 encoding support.

```powershell
.\.venv\Scripts\python.exe -B video_summarization_lab3_final.py --no-open
```

### Timing and execution notes

The first complete run took **21.823 seconds**. The recorded rerun took **30.609 seconds**, including 7.916 s for input checks, 0.143 s for model loading, 0.289 s for the forward and predict calls, 0.007 s for post-processing and F1, 15.672 s for encoding and source-timestamp checks, 2.475 s for export verification, and 4.095 s for figures. These timings stop before the player interaction. The separate all-frame comparison checked the MP4 whose byte hash was reproduced on the rerun.

Step 2 added `scripts/summarize_video.py`, `scripts/dsnet_postprocess.py`, and the artifacts listed above. The strict checkpoint loader was extracted into a helper in `scripts/verify_step1.py` so both stages use the same loading logic. The Step 1 verifier reproduced the saved results apart from elapsed times. All four verified resource hashes and the original model files matched their Step 1 versions.

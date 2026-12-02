# Lab 2 Video Retrieval with ViSiL

Follow the [installation and lab commands](../README.md) to reproduce the lab. This page records resource checks, the retrieval protocol, and experimental results.

## Reproduce Step 1

Use 64-bit CPython 3.7.9 and TensorFlow 1.15.0 on an x86-64 CPU. The Windows run used NumPy 1.18.5 and the FFmpeg binary supplied by `imageio-ffmpeg==0.4.9`. The model files under `scripts/visil_tf/model` are from the authors' TensorFlow commit `0971e54fb8325fceb1bc9748ecbfe4c66e5dabd2`, with the [upstream Apache 2.0 license](scripts/visil_tf/LICENSE). [CPython 3.7.9](https://www.python.org/downloads/release/python-379/) · [TensorFlow 1.15.0 wheels](https://pypi.org/project/tensorflow/1.15.0/#files) · [ViSiL source](https://github.com/MKLab-ITI/visil/tree/0971e54fb8325fceb1bc9748ecbfe4c66e5dabd2)

From the Lab 2 folder in PowerShell, run these commands after installing 64-bit Python 3.7.9 and staging the TensorFlow archive below.

```powershell
py -3.7 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --retries 5 --timeout 30 -r requirements.txt
.\.venv\Scripts\python.exe -B -m scripts.prepare_dataset --review
.\.venv\Scripts\python.exe -B -m scripts.verify_visil --offline
```

On Linux x86-64, create the environment with `python3.7 -m venv .venv` and use `.venv/bin/python` in the following commands. If you already have FFmpeg with the H.264 encoder, pass its executable path with `--ffmpeg`. The `--review` option generates contact sheets of the sampled frames.

The preparation script fetches and verifies TVSum, decodes its 50 source videos, and builds the local clips and CSVs. The model verification script verifies and extracts the staged ViSiL checkpoint and runs one prepared query–candidate pair through the full network. To prepare the two archives separately, use `python -B -m scripts.resources all`.

### Manual download fallback

The preparation script verifies size and SHA-256 before extraction. Stage the authors' TensorFlow archive under `resources/downloads/`. For a fully offline setup, also stage the TVSum archive there. Keep both archives intact.

| Save as | Bytes | SHA-256 | Official download |
| --- | ---: | --- | --- |
| `tvsum50_ver_1_1.tgz` | 671,779,858 | `407d340bcd06fdc6d17374ebe6760b4a96816bcace228559c8283d9fb2520dea` | [TVSum v1.1 archive](https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz) |
| `visil-tensorflow-ckpt.zip` | 358,889,272 | `d235e1ce56d39782a7faf81a0713262672aeb7564b831572acc0c7a9ee8da764` | [Authors’ release discussion, TF download](https://github.com/MKLab-ITI/visil/issues/24) |

The author-posted TF archive matches the size and SHA-256 above. The saved model verification records the same digest and documents the restored TensorFlow variables and PCA checks. [Model verification](results/step1/model_verification.json)

Run `python -B -m scripts.resources all --offline` using the environment above, then repeat the dataset and model commands with `--offline`. To import verified archives from other locations, pass their paths to `python -B -m scripts.resources all --offline --tvsum-archive <path> --visil-archive <path>`.

## Model verification

| Resource | Verification result |
| --- | --- |
| PyTorch checkpoint from issue #24 | The live mirror delivered all 389,643 bytes and matched SHA-256 `23f5991ed9c2cfeb7484da1144dd0a6540dedfe1eae040fe4602649b012adcef`. The checkpoint loaded as nine finite tensors for attention and the temporal comparator. |
| PyTorch PCA | The official PyTorch extractor requests `pca_resnet50_vcdb_1M.pth` separately. The HTTP and HTTPS endpoints both timed out, and issue #24 leaves this separate file unresolved. |
| Original TensorFlow checkpoint from issue #24 | The verified ZIP provides the matching ResNet50 checkpoint and `ckpt/resnet/pca.npz`. The PCA mean, eigenvalues and eigenvectors are finite float32 arrays with shapes `(3840,)`, `(3840,)` and `(3840, 3840)`. All eigenvalues are positive. |

[Official PyTorch extractor and layers](https://github.com/MKLab-ITI/visil/tree/pytorch/model) · [Authors' alternate checkpoints in issue #24](https://github.com/MKLab-ITI/visil/issues/24) · [Original TensorFlow implementation](https://github.com/MKLab-ITI/visil)

The CPU smoke test restored 265 ResNet50 variables, one attention variable and eight temporal CNN variables. Q01 and C01 yielded tensors of shape `10 × 9 × 3840` and `12 × 9 × 3840`. The official regional Chamfer output was `10 × 12`. The temporal comparator produced a `2 × 3` map and the final query-to-candidate score was **0.892232**. See [model_verification.json](results/step1/model_verification.json).

## Dataset and relevance

TVSum v1.1 was released for video summarization. All 50 sources decoded successfully in this run, yielding 352,355 video frames. Observed video durations range from 98.131 s (`EE-bNr36nyA`) to 647.514 s (`cjibtmSLxQ4`). This retrieval protocol assigns a single ten-second query to each of ten sources and uses ten other sources for the unrelated candidates. [TVSum dataset and authors](https://github.com/yalesong/tvsum)

| Clips | Count | Nominal duration | Actual samples per clip |
| --- | ---: | ---: | ---: |
| Queries | 10 | 10 s | 10 |
| Matching candidates | 10 | 12 s | 12 |
| Same-source nonoverlapping candidates | 10 | 12 s | 12 |
| Unrelated candidates | 10 | 12 s | 12 |

Relevance requires a shared sequence of identifiable actions or shots. Each matching clip starts three seconds after its query, overlaps for seven seconds and uses a center crop retaining 90% of the image width and height, rounded down to even pixel dimensions. Each same-source negative shows a different section and a different action or scene. For Q04, the earlier ingredient rundown shares the kitchen background with the query, which shows the presenter assembling the sandwich. All 40 clips were reviewed through their sampled frames. The relevance matrix contains 10 positives and 290 negatives, including the 10 same-source negatives.

The source intervals in `protocol/segments.csv` use seconds and an exclusive end time. Each MP4 is silent H.264 at its native playback cadence. The decoded queries lasted 9.977–10.010 s and the decoded candidates lasted 11.970–12.012 s. Consecutive sampled frames were 1.000–1.001 s apart. `data/sampled_frames.csv` records the clip timestamps, estimated source timestamps and RGB SHA-256 digests for all 460 samples.

| File | Contents |
| --- | --- |
| [protocol/segments.csv](protocol/segments.csv) | Reviewed source intervals and scene descriptions used to rebuild the dataset |
| `data/sources.csv` | 50 verified IDs with source paths, observed durations, frame counts, titles and hashes |
| `data/queries.csv` and `data/candidates.csv` | Clip IDs, project-relative paths, TVSum IDs, segment timings, frame counts and digests |
| `data/relevance.csv` | 300 labelled query–candidate pairs with visual evidence |
| `data/sampled_frames.csv` | 460 actual sample timestamps and frame hashes |
| `data/clips/` | 40 playable MP4s generated by the preparation script |
| [Q01 contact sheet](results/step1/contact_sheets/Q01.jpg) | Sampled query, match, same-source negative and unrelated candidate |

## Execution record

On this machine, the first command imported the local copies of the two official archives. The next two commands reused only the archive and checkpoint files inside this lab folder. The versions of all pinned packages matched in the tested Python 3.7.9 environment.

```text
python scripts/resources.py all --offline --tvsum-archive <local-TVSum-archive> --visil-archive <local-TensorFlow-archive>
python scripts/prepare_dataset.py --offline --review
python scripts/verify_visil.py --offline
```

| Check or issue | Observed result |
| --- | --- |
| HTTP and integrity | Python 3.7.9 downloaded the first 65,536 bytes of each release and matched them to the verified local copies. Both transfers resumed against the live official servers for the last 65,536 bytes and passed full SHA-256 verification. A simulated interruption resumed at the saved offset. The importer rejected a same-length file with an incorrect hash. |
| Development runtime | The cached Windows embeddable Python omitted the script directory from its import path. The actual Python 3.7.9 runs added it through `sys.path` before invoking the scripts. The normal venv commands above use the standard script import path. |
| Clip review | An early preview requested a timestamp beyond the shortest source, so its preview was regenerated at an earlier timestamp. The frame-by-frame review identified visually ambiguous negatives based on the original intervals. Those intervals were changed and the dataset rebuilt. |
| Model startup | TensorFlow emitted legacy API warnings and CUDA initialization error 303. The full smoke test completed on CPU. |

The setup used verified local archive bytes and tested HTTP download starts and resumptions. See [dataset_preparation.log](results/step1/dataset_preparation.log), [model_verification.log](results/step1/model_verification.log) and [model_verification.json](results/step1/model_verification.json) for the actual run output.

The data and feature manifests listed above are generated by the preparation and extraction scripts.

## Step 2 Video feature extraction

After the Step 1 model and dataset checks, run the extraction and an optional cache verification from the Lab 2 folder with the same Python environment.

```powershell
.\.venv\Scripts\python.exe -B scripts/extract_features.py
.\.venv\Scripts\python.exe -B scripts/extract_features.py --verify-only
```

The script uses the locally verified checkpoint and the Step 1 sampler. It checks each MP4 digest and compares the actual decoded frame timestamps and RGB digests to `data/sampled_frames.csv` before extraction. The authors' ResNet50, PCA and attention layers produce a `float32` array with axes for sampled frames, regions and descriptor values. Each `data/features/<video_id>.npz` stores that array with the video and source IDs, clip path and digest, frame indices, clip timestamps and estimated source timestamps. The script reloads each new file to verify its metadata, dimensions, finite values and exact agreement with the extracted array.

The observed CPU run used Python 3.7.9, TensorFlow 1.15.0, NumPy 1.18.5 and FFmpeg 4.2.2. It extracted and verified 40 files in **91.763 seconds**, including 71.942 seconds for clip processing and feature verification. The query arrays measured `10 × 9 × 3840` and the candidate arrays measured `12 × 9 × 3840`. All 460 samples were in temporal order, with consecutive timestamps 1.000–1.001 seconds apart. The cache occupied 63,909,160 bytes.

The full model scored the saved Q01 and C01 arrays at **0.8922321200370789**, an exact match to Step 1. The frame similarity matrix measured `10 × 12` and the temporal CNN output measured `2 × 3`. The cache verification reused all 40 files in **23.284 seconds** and reproduced the same score. An additional read-back check matched the NPZ digests and frame metadata and confirmed that the loader rejects a video ID mismatch and reversed frame indices.

The recorded Windows runs used the Step 1 embeddable interpreter through the launcher below, with `$tfPython` pointing to that interpreter. The extraction output was captured in [feature_extraction.log](results/step2/feature_extraction.log). The [verification report](results/step2/feature_verification.json) records the result and the digests of the 40 NPZ files.

```powershell
& $tfPython -B -c "import runpy, sys; sys.path.insert(0, 'scripts'); sys.argv=['scripts/extract_features.py']; runpy.run_path(sys.argv[0], run_name='__main__')"
& $tfPython -B -c "import runpy, sys; sys.path.insert(0, 'scripts'); sys.argv=['scripts/extract_features.py','--verify-only']; runpy.run_path(sys.argv[0], run_name='__main__')"
```

TensorFlow emitted legacy API warnings and CUDA initialization error 303. Both runs completed on CPU. Before and after checksums matched for all 64 checked Step 1 inputs, including the MP4s, metadata, relevance labels, preprocessing code, checkpoint and PCA files.

## Step 3 Video retrieval and evaluation

From the Lab 2 folder, use the same environment to evaluate the prepared dataset or search the gallery with a video file.

```powershell
.\.venv\Scripts\python.exe -B scripts/retrieve_videos.py --benchmark
.\.venv\Scripts\python.exe -B scripts/retrieve_videos.py --query "data/clips/candidates/C01.mp4"
```

For your own query, replace the path with a video that yields at least four actual frames at approximately 1 FPS. The command opens the Top-3 PNG with the default image viewer. Add `--no-show` to save the result in a headless run.

The benchmark verifies all 40 saved feature digests and sends the cached arrays to the authors' similarity graph in the query-to-candidate direction. Each comparison uses the regional Chamfer matrix, the pretrained temporal CNN, clipping to `[-1, 1]` and final Chamfer aggregation. All 300 comparisons passed finite-output, clipping and aggregation checks. The Q01 to C01 video score matched Step 2 exactly. An independent regional Chamfer calculation for that pair agreed within `2.98e-8`. Candidates rank by descending full-precision score, with candidate ID as the tie-breaker.

**The Top-3 hit rate was 100% (10/10).** All ten labeled matches ranked first. Scoring 300 pairs took **1.554 seconds** on CPU, and the complete benchmark with model loading, checks and figure generation took **34.242 seconds**. An independent check reconstructed the rankings and hit outcomes from the scores and original labels.

| Output | Contents |
| --- | --- |
| [scores.csv](results/step3/scores.csv) | All 300 directed query-to-candidate scores |
| [top3.csv](results/step3/top3.csv) | 30 ranked results with scores and relevance labels |
| [relevance.csv](results/step3/relevance.csv) | Byte-for-byte copy of the established relevance annotations |
| [evaluation.csv](results/step3/evaluation.csv) | Match rank and hit for each query, plus the aggregate hit rate |
| [Retrieval figures](results/step3/retrieval/) | Ten PNGs with three representative frames for the query and each ranked candidate |
| [Similarity maps](results/step3/similarity/) | Three raw regional Chamfer heatmaps with clip-time axes and a shared color scale from 0 to 0.25 |
| [Individual Top-3 figure](results/step3/individual_top3.png) and [CSV](results/step3/individual_top3.csv) | Latest individual query result |
| [Verification report](results/step3/retrieval_verification.json) | Timing, numeric checks and case measurements |

### Successful case and closest distractor

Q01 retrieved C01 at rank 1 with a score of **0.892232**. The high-similarity cells follow the three-second shift between the tire inspection clips. The strongest frame pair is Q01 at 4 s and C01 at 1 s, which both correspond to 44 s in the original video. The mean regional similarity at aligned times was 0.2024, compared with 0.0997 across the other frame pairs. [Q01 retrieval figure](results/step3/retrieval/Q01.png) · [Q01 to C01 map](results/step3/similarity/successful_match.png)

Q04 produced the closest distractor in the run. The earlier ingredient rundown C14 shared the presenter, kitchen and camera view with Q04, and it ranked second at **0.773305**. Those recurring visual details produce a broad region of moderate frame similarities. The actual sandwich-assembly match C04 produced a brighter offset diagonal and ranked first at **0.877226**. The Q04 retrieval was a Top-3 hit. [Q04 retrieval figure](results/step3/retrieval/Q04.png) · [Q04 to C04 map](results/step3/similarity/comparison_match.png) · [Q04 to C14 map](results/step3/similarity/distractor.png)

### Individual query checks

An individual search uses the prepared candidate features. For a new clip, the original ViSiL pipeline extracts the query features once. The search excludes gallery entries with the same file SHA-256 or with the same ordered RGB samples and timestamps. An input that matches a prepared clip can reuse that clip's saved features.

| Test | Observed result |
| --- | --- |
| An eight-second trim and crop of Q05 | Extracted eight query samples, scored 30 candidates and retrieved C05 first at 0.936606. Full run 24.300 s. |
| C01 remuxed into a Matroska file | Recognized the same samples despite the changed file digest, reused C01 features, excluded C01 and scored the remaining 29 candidates. Full run 20.185 s. |
| C01 MP4 with the normal viewer launch | Excluded C01, returned C02, C29 and C09, and requested the default Windows image viewer successfully. Full run 19.194 s. |
| Missing path, corrupted MP4 and two-second clip | Each returned exit code 1 with a specific error. The short clip provided two actual sampled frames. |

The same embeddable Python used in Steps 1 and 2 ran both modes. The benchmark and desktop test used the following launch commands with `$tfPython` pointing to that interpreter. The individual test log records the transient fixture paths and command options.

```powershell
& $tfPython -B -c "import runpy, sys; sys.path.insert(0,'scripts'); sys.argv=['scripts/retrieve_videos.py','--benchmark']; runpy.run_path(sys.argv[0],run_name='__main__')"
& $tfPython -B -c "import runpy, sys; sys.path.insert(0,'scripts'); sys.argv=['scripts/retrieve_videos.py','--query','data/clips/candidates/C01.mp4']; runpy.run_path(sys.argv[0],run_name='__main__')"
```

The first benchmark completed scoring and hit a Pillow type error while rendering the heatmap. The renderer now supplies native integer RGB values, and the rerun saved all outputs. TensorFlow emitted its legacy API and CUDA initialization messages during successful CPU runs. The sandbox denied the first Windows viewer launch with error 5. The normal desktop run successfully passed the generated PNG to the viewer. [Benchmark log](results/step3/benchmark.log) · [Individual test log](results/step3/individual_tests.log)

## TVSum video credits

The retrieval figures, contact sheets, and screenshots show selected frames from trimmed TVSum50 clips, with crops applied to the matching candidates. The TVSum release identifies the source videos as CC BY 3.0. The table credits the titles and source channels where available. The entries identified by TVSum ID use titles from the v1.1 release index. [TVSum release](https://github.com/yalesong/tvsum) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · [Clip protocol](protocol/segments.csv)

| Clips | Source video | YouTube channel |
| --- | --- | --- |
| Q01, C01, C11 | [How to use a tyre repair kit - Which? guide](https://www.youtube.com/watch?v=98MoyGZKHXc) | Which? |
| Q02, C02, C12 | [The stuck truck of Mark, The rut that filled an afternoon.](https://www.youtube.com/watch?v=HT5vyqe0Xaw) | martin ewen |
| Q03, C03, C13 | [How to easily cut a dog's or cat's nails without stressing the animal.](https://www.youtube.com/watch?v=0tmA_C6XwfM) | Gloria.thebrand |
| Q04, C04, C14 | [Reuben Sandwich with Corned Beef & Sauerkraut](https://www.youtube.com/watch?v=Hl-__g2gn_A) | dianedimeo |
| Q05, C05, C15 | [Singapore Parkour Free Running \| JC Boy Late for School](https://www.youtube.com/watch?v=XkqCExn6_Us) | Nachos |
| Q06, C06, C16 | Chinese New Year Parade 2012 New York City Chinatown (`91IHQYk1IQM`) | Unavailable |
| Q07, C07, C17 | [CASACL - Flashmob in Copenhagen underground - Peer Gynt](https://www.youtube.com/watch?v=_xMr-HKMfVA) | Claudio Silva Aravena (CASACL) |
| Q08, C08, C18 | [Beekeeping101.mov](https://www.youtube.com/watch?v=WxtbjNsCQ8A) | Jack Hubbard |
| Q09, C09, C19 | [Pure Fix TV: How to Wheelie](https://www.youtube.com/watch?v=iVt07TCkFM0) | Pure Cycles |
| Q10, C10, C20 | [Will A Cat Eat Dog Food?](https://www.youtube.com/watch?v=-esJrBWj2d8) | field16 |
| C21 | [When to Replace Your Tires GMC](https://www.youtube.com/watch?v=XzYM3PfTM4w) | Alma-Benz |
| C22 | [Electric cars making earth more green](https://www.youtube.com/watch?v=akI8YFjEmUw) | itstvnz |
| C23 | [Vlog #509 I'M A PUPPY DOG GROOMER! September 13, 2014](https://www.youtube.com/watch?v=Bhxk-O1Y7Ho) | Ms Kendall G |
| C24 | [Saigon Sandwich - Vietnamese Sandwiches in San Francisco CA](https://www.youtube.com/watch?v=37rzWOQsNIw) | Nguyen Thi Tuyet |
| C25 | Vivencias: Jam Parkour Viña del Mar 2012 (`PJrm840pAUI`) | Unavailable |
| C26 | 2013 Alumnae Parade & Laurel Chain Ceremony (`RBCABdttQmI`) | Unavailable |
| C27 | [Bluffton Teachers Flash Mob Dance (A Staff that Cares About Their Students)](https://www.youtube.com/watch?v=xmEERLqJ2kU) | Ben Dailey |
| C28 | [Paper Wasp Removal \| From the Ground Up](https://www.youtube.com/watch?v=EE-bNr36nyA) | UWyoExtension |
| C29 | [How to lock your bike. The RIGHT way!](https://www.youtube.com/watch?v=JgHubY5Vw3Y) | Pure Cycles |
| C30 | [TODAY- Obie the obese dog works toward weight loss](https://www.youtube.com/watch?v=jcoYJXDG9sw) | Елена Тодосийчук |

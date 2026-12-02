# Content assessment for AwmHb44_ouw

The 52.886-second summary captures the subject of the source video and several stages of the work on the off-road tire. I compared the exported contact sheet, the selected source intervals, and source frames across the full 5:53.587 video. Times below refer to the original video. [Representative export frames](representative_frames.png) · [Selected source and summary intervals](selected_segments.csv)

## Retained content

- **00:00–00:03.4 and 00:19.8–00:22.9.** The opening shows a tire on a yellow wheel, then an off-road tire laid out beside a spray bottle and a hand tool. These views establish the subject and materials quickly.
- **00:56.5–01:02.0.** A driveway and parked-vehicle cut supplies setting. It uses part of the short summary before the closer views of the tire.
- **01:48.7–01:51.2 and 01:54.3–02:00.1.** Close-ups show a hand pointing to the wheel rim and the edge where the tire meets it. Around 03:07–03:10, the hand and a tool are visible at the rim.
- **03:33.0–03:35.8, 04:30.8–04:35.2, and 04:57.0–05:02.4.** Later shots show the loose inner tube, continued hand work around the rim, and a close-up of the valve area.

## Omitted content

- **00:22.9–00:56.5.** The cut skips part of the introduction, including the presenter facing the camera at 00:30 and 00:40.
- **03:43.4–04:30.8.** The longest gap during the hands-on portion covers closer handling of the inner tube around 03:50, followed by more tool work at the tire edge around 04:10–04:20. The cut compresses the transition from the loose tube to work on the wheel rim.
- **05:02.4–05:53.6.** The summary ends after the close work at the valve area. The source continues with a wider view of the tire and tools around 05:10 and a closing section with the presenter facing the camera.

## Evaluation and limitations

The mean frame-overlap F1 across the 20 TVSum reference summaries was **0.6805**, with a range of **0.5063–0.8217**. This measures agreement for this held-out video. The skipped interval after 03:43 illustrates how a summary can preserve visual highlights and still leave a gap between procedural steps. [Metrics](metrics.json) · [Importance timeline](importance_timeline.png)

The feature sequence represents the source about every 0.5005 seconds, which limits the detail available for rapid hand movements. The authors’ objective adds each segment’s mean score once and charges its full frame length, so several short high-scoring views can win against a longer continuous demonstration. The 27 selected segments include one lasting about 0.70 seconds. The silent export presents the visual actions, with the presenter’s explanations left out of the demonstration.

# AI Slop Detector

A Chrome extension for YouTube. Click it while watching a video and it gives a probability that the video is AI generated, plus three sub-scores that act as the reasons.

```
Likely AI
87% chance it's AI
Voice      94%
Visuals    71%
Metadata   40%
```

It scores the current video only, not the channel. The result is a probability, not proof.

*Demo GIF to be added once the extension has been recorded in use.*

## Try it

The backend is deployed on AWS at `https://d2j1p7mx60szmz.cloudfront.net` and the extension already points at it, so there is nothing to run yourself: no server, no Python, no API key. The extension is not on the Chrome Web Store yet, so it is installed by hand:

1. Download this repository: the green **Code** button, then **Download ZIP**, and unzip it. Or `git clone` it.
2. Open `chrome://extensions` in Chrome and turn on **Developer mode** (top right).
3. Click **Load unpacked** and pick the `extension` folder inside the download.
4. Optional: click the puzzle piece in the toolbar and pin **AI Slop Detector**.
5. Open any YouTube video or Short, let it play, and click the extension's icon.

The scan shows a result straight away from the visuals and metadata. The voice check needs 20 seconds of the video to have played, with sound, at normal speed, and the score updates by itself once it has. If you clicked after watching for 20 seconds, the full result comes back at once.

Good to know:

- A scan with the voice check takes about 5 to 20 seconds, since the server runs on a small CPU. Results are cached for 7 days, so opening the extension again on the same video is instant.
- The backend shares one YouTube API key with a daily limit. If the popup says **Daily YouTube limit reached**, try again after midnight Pacific time.
- To update, download the repository again, replace the old folder, and click the reload arrow on the extension in `chrome://extensions`.

## Deployment

```mermaid
flowchart LR
    X[Extension] -- HTTPS --> CF[CloudFront]
    CF -- HTTP, only CloudFront is allowed in --> EC2[EC2 t3.small<br/>Docker container]
    EC2 --> SSM[SSM Parameter Store<br/>YouTube API key]
    EC2 --> CW[CloudWatch Logs]
    GH[GitHub Actions] -- OIDC, no stored AWS keys --> ECR[ECR image registry]
    GH -- SSM Run Command, no SSH --> EC2
    ECR --> EC2
```

- **Hosting:** one EC2 `t3.small` runs the Docker image behind CloudFront, which provides the HTTPS URL. The server's firewall only accepts CloudFront, it has no SSH, and the voice model runs with int8 weights so it fits in 2 GB. About $22 a month.
- **Continuous deployment:** every push and pull request runs the Python and extension tests in GitHub Actions. A push to `main` that changes the backend also builds the image, pushes it to ECR, swaps the container on the server through SSM, and checks that `/health` serves the new model version (`.github/workflows/deploy.yml`).
- **Infrastructure as scripts:** `infra/aws_setup.sh` creates everything with the AWS CLI and is safe to rerun: the budget alert, ECR, the encrypted key, logs, IAM roles including the GitHub OIDC deploy role, the server, the fixed IP and CloudFront. `infra/aws_teardown.sh` deletes all of it.

## How a request flows

```mermaid
flowchart TD
    W[While you watch, the content script keeps<br/>the first 20 s of the video's audio in memory] -.-> C
    A[User clicks the extension on a video] --> B{GET /score/id<br/>cached?}
    B -- yes --> H[Popup shows the result]
    B -- no --> C{20 s of audio<br/>heard yet?}
    C -- yes --> D[Background worker sends<br/>video ID and clip to POST /score]
    C -- no --> N[POST /score without audio,<br/>instant result, voice pending]
    N -. once 20 s have played .-> D
    D --> E[Backend fetches metadata and<br/>3 auto frames with the collector code]
    E --> F1[Voice: pretrained detector on the clip]
    E --> F2[Visuals: CLIP probe trained on<br/>public AI and real images]
    E --> F3[Metadata: LightGBM on engineered features]
    F1 --> G[Stacking logistic regression]
    F2 --> G
    F3 --> G
    G --> I[Cache by video ID for 7 days]
    I --> H
```

The audio comes from the browser because YouTube blocks yt-dlp from cloud IPs. A scan never waits for it: without 20 seconds of audio yet, the popup shows the visuals and metadata result at once and fills in the voice when enough has played. The YouTube API key stays on the backend and is never in the extension.

## How the scores work

- **Voice** is a pretrained synthetic speech detector, [Gustking/wav2vec2-large-xlsr-deepfake-audio-classification](https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification). The clip is cut into 5 second windows and the fake probabilities are averaged. It was picked by comparing 4 candidates in `src/eval_voice.py`. On the CPU server it runs with int8 weights: 3.5 times smaller and about twice as fast, with scores within 0.006 of the full model on average (correlation 0.9986 on 29 of our clips).
- **Visuals** embeds each of the video's 3 auto generated frames with CLIP (ViT-B-32), scores each with a logistic regression, and averages the scores. The thumbnail is left out, because real thumbnails are edited so heavily that they look AI generated. The logistic regression is trained in `src/visual_probe.py` on about 105,000 public images, not on our videos:
  - AI images from 228 image generators, including Midjourney, DALL-E, Imagen, Firefly, FLUX and Ideogram
  - frames from 9 AI video generators, including Veo 3.1, Kling, Sora 2, Hailuo, Seedance, Wan and Vidu
  - real photos, and real frames and thumbnails from YouTube videos uploaded before AI video tools existed

  Every training image is cropped, letterboxed and JPEG compressed to look like YouTube's frames. It catches generators it was never trained on with AUC 0.96 to 0.99.
- **Metadata** is a LightGBM model on 25 features from the title, description, tags, engagement and channel stats, trained on `label`. All of them are defined in `src/features.py`.
- **Overall** is a logistic regression over the logits of the three sub-scores. Metadata goes in as out of fold scores. Voice and visuals come from pretrained models that never saw our videos, so they go in as they are. A second stacker without voice is used when audio could not be recorded.

Training and serving share the same feature code in `src/features.py`, and `src/evaluate.py` scores through the same `score_row` function the API uses.

The verdict is `likely_ai` above the unsure band, `likely_human` below it, and `unsure` inside it. The band is the F1 best threshold from cross validation, plus or minus 0.15.

## Metrics

Trained on 82 videos from 19 channels. Test set is 10 videos from 2 channels. Train and test never share a channel. From `reports/cv_metrics.json` and `reports/test_metrics.json`.

| Model | Target | CV AUC | CV AP | CV precision | CV recall | CV F1 | Test AUC | Test AP | Test precision | Test recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stacker, full | label | 0.806 | 0.616 | 0.636 | 0.667 | 0.651 | 1.000 | 1.000 | 1.000 | 0.200 | 0.333 |
| Stacker, no voice | label | 0.676 | 0.456 | 0.500 | 0.571 | 0.533 | 1.000 | 1.000 | 0 | 0 | 0 |
| Metadata | label | 0.878 | 0.799 | 0.789 | 0.714 | 0.750 | 1.000 | 1.000 | 0 | 0 | 0 |
| Visuals | ai_visuals | 0.814 | 0.614 | 0.833 | 0.455 | 0.588 | n/a | n/a | 0 | 0 | 0 |
| Voice | ai_voice | 0.884 | 0.701 | 0.696 | 0.762 | 0.727 | 0.960 | 0.967 | 1.000 | 0.800 | 0.889 |

For Visuals and Voice, the CV columns are their scores on the train split, which they were never trained on. Precision, recall and F1 use thresholds fixed during training.

**These numbers are provisional, do not read much into them yet.**

- The dataset is 92 of the planned 400 videos.
- `ai_visuals` means the video is mainly AI footage. AI tutorial channels with a real presenter showing AI clips are labeled 0. The train split has only 11 videos with AI visuals, from 3 channels.
- The test set has 2 channels and no videos with AI visuals, so Visuals cannot be measured there at all. The overall score ranks every test video correctly (AUC 1.000), but the AI channel there has an AI voice over normal looking footage, and only 1 of its 5 videos is above the threshold.
- The metadata model leans on channel size. `log_channel_subs` has most of the feature importance because the real videos are mostly from large creators and the AI ones from small channels. Expect small real creators to be over flagged until the data has real videos from small channels and AI videos from large ones.
- Visuals flags clean flat animation, such as Kurzgesagt, as AI.

## Run locally

Needs Python 3.12 or newer, ffmpeg on the PATH, and a YouTube Data API key.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
"YOUTUBE_API_KEY=your-key" | Out-File -Encoding ascii .env

uvicorn api:app --app-dir src --port 8000
```

Then load the extension: open `chrome://extensions`, turn on Developer mode, click **Load unpacked** and pick the `extension` folder. `extension/config.js` points at the deployed backend. To use a local backend, set it to `http://localhost:8000` and add `http://localhost:8000/*` to `host_permissions` in `extension/manifest.json`.

Run the tests with `pytest`, and the extension tests with `node --test tests/extension/background.test.mjs tests/extension/content.test.mjs`.

With Docker:

```powershell
docker build -t ai-slop-detector .
docker run --env-file .env -p 8000:8000 ai-slop-detector
```

## Add data

```powershell
python src/collect.py "<youtube link>" <ai_voice 0|1> <ai_visuals 0|1> <ai_thumbnail 0|1>
python src/collect.py stats
```

`ai_visuals` is about the video itself, `ai_thumbnail` about the thumbnail only. Each new row gets its train or test split straight away from a hash of its channel ID, so adding data never moves existing videos. Keep to 5 videos per channel. Adding a video that is already in the database updates its labels.

## Retrain

```powershell
python src/features.py     # only computes videos missing from the voice cache
python src/eval_voice.py   # optional, compares the voice detectors again
python src/train.py        # writes models/ and reports/cv_metrics.json
python src/evaluate.py     # scores the test split, reports/test_metrics.json
```

Only `evaluate.py` reads the test split. Do not tune anything based on its output. A retrain gets a new model version, which invalidates the score cache.

The visuals probe does not need retraining when you add videos. To rebuild it from scratch, about 45 GB of downloads that are deleted as they are processed, leaving about 300 MB in `data/external`:

```powershell
python src/visual_probe.py build   # download, make look like YouTube images, embed
python src/visual_probe.py train   # writes models/visual_probe.joblib and reports/visual_probe_eval.json
```

## Data credits

- [Community Forensics](https://huggingface.co/datasets/OwensLab/CommunityForensics) (Park and Owens, CVPR 2025). The commercial-model images are CC BY 4.0. [Community Forensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) is CC BY-NC-SA 4.0, for non-commercial use, so this project is non-commercial.
- [GraftSet-Video](https://huggingface.co/datasets/simuler/GraftSet-Video), Apache-2.0.
- [YouTube-8M](https://research.google.com/youtube8m/) (Google), used for the IDs of real YouTube videos uploaded from 2016 to 2018.

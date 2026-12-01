# AI Lip Reader (CorpusCommotion, CS 4343)

Word-level lip reading on the GRID corpus with a 3D CNN. Each training example is
the mouth-crop video of **one word**, labeled with one of GRID's **51 words**.

Run everything from the repo root. Needs Python 3.10+ and `pip install -r requirements.txt`.

```
lipreader/
├── data/                  # dataset lives here (EGCLLC/ is git-ignored)
│   ├── manifest.csv       # made by build_manifest.py: one row per word clip
│   ├── splits.json        # which speakers are train / val / test
│   ├── vocab.json         # the 51 words and their label ids
│   └── cache/64x128_gray/ # made by cache_clips.py: packed frames for fast training
├── scripts/
│   ├── inspect_data.py    # step 2: look at the raw data
│   ├── build_manifest.py  # step 3: cut sentences into word clips + speaker split
│   ├── check_pipeline.py  # step 4: leakage check, class balance, speed, sample picture
│   └── cache_clips.py     # step 5: pack clips into one file per split (fast loading)
└── src/
    ├── grid_vocab.py      # fixed GRID vocabulary and label ids
    ├── grid_files.py      # finds frames/alignments on disk
    └── lipdata.py         # PyTorch Datasets + collate function for the model
```

## Data setup

### 1. Download and extract (~15 GB download; leave ~50 GB free while extracting)

Git keeps a second copy of the downloaded files inside `data/EGCLLC/.git`, so disk
use peaks at roughly three times the download. Start this first: it is the slowest
step (extracting ~2.5 million small JPEGs can take up to an hour).

```bash
mkdir -p data && cd data
git lfs install
git clone https://huggingface.co/datasets/SilentSpeak/EGCLLC
cd EGCLLC
tar -xvf lip_images.tar
tar -xvf GRID_alignments.tar
tar -xvf lip_coordinates.tar      # optional: lip landmarks, not used by the baseline
cd ../..
```

After extracting, delete the `.tar` files and the `data/EGCLLC/.git` folder to get
the space back (the dataset then takes about 15–20 GB). If the
extracted folders are not named `lip_images` and `GRID_alignments`, pass
`--images <name> --aligns <name>` to every script below.

### 2. Inspect the data

```bash
python scripts/inspect_data.py
```

What you should see (write the real numbers in the team notes):

| Check | Expected |
|---|---|
| Speakers | 33 (s1–s34, no s21) |
| Videos with both frames and alignments | about 33,000 |
| Image size | 160 x 80 (W x H) |
| Frames per video | 75 (a few may be shorter) |
| Units per frame in `.align` files | 1000 (so frame = timestamp / 1000) |

If units per frame is not about 1000, pass the printed number as
`--units-per-frame` in step 3.

### 3. Build the word-clip manifest and the speaker split

```bash
python scripts/build_manifest.py
```

- Drops `sil` / `sp` tokens and cuts each sentence into its 6 words.
- Splits **by speaker** (default 20 train / 6 val / 7 test, about 60/20/20 of clips,
  fixed seed 4343), so test speakers are never seen in training. This is what
  "unseen speakers" in our research questions means, and it stops words from the
  same sentence leaking across splits.
- Commit `data/manifest.csv`, `data/splits.json` and `data/vocab.json` so the
  whole team uses the identical split.

### 4. Check the pipeline

```bash
python scripts/check_pipeline.py
```

It must print `PASS` for leakage. Then look at:

- **Class balance:** letters have far fewer examples per word than commands/colors.
  Report per-category accuracy, and consider a weighted loss.
- **`checks/sample_clips.png`:** every row should be a mouth saying that word.
  If rows look shifted (mouth still closed for the whole clip, or cut off),
  the timestamps are being converted wrong.
- **Loader speed:** reading the JPEGs directly is slow (hours per pass on a hard
  drive), which is why step 5 exists.

### 5. Build the fast cache (do this once)

```bash
python scripts/cache_clips.py
python scripts/check_pipeline.py --cache data/cache/64x128_gray
```

`cache_clips.py` reads every video once, resizes the frames to 64 x 128 grayscale,
and packs them into one file per split under `data/cache/64x128_gray/` (about
15 GB). It only keeps the speaking part of each video plus 2 frames each side.
It checks disk space first and prints a time estimate as it goes; if it is
interrupted, run it again. Use `--rgb` for color (about 3x the space).

The second command repeats the checks on the cache: the loader speed should drop
from hours to minutes, and `checks/sample_clips_cache.png` should look like
`sample_clips.png` in gray. To give the dataset to a teammate, copy the
`data/cache/64x128_gray/` folder: a few big files copy far faster than 2.5
million small ones.

### 6. Using the data in the model

```python
from torch.utils.data import DataLoader
from src.lipdata import CachedWordClips, collate_pad, time_mask

cache = "data/cache/64x128_gray"
train = CachedWordClips(cache, "train", flip=True)   # normalized with stats.json
val = CachedWordClips(cache, "val")
loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=2,
                    collate_fn=collate_pad, persistent_workers=True)

for x, labels, lengths, idx in loader:
    # x (B, 1, T, 64, 128), zero-padded in time; lengths = real frames per clip
    ...
```

- **RQ2 (video quality):** build the **test** set with `quality_scale=0.5` / `0.25`
  or `blur_sigma=1.0` / `2.0` and compare accuracy.
- **Short words:** some words are only 1–2 frames. `pad_frames=1` or `2` adds
  context around each word (the cache stores 2 extra frames per side).
- **Quick experiments:** pass `speakers=["s1", "s2", ...]` to use fewer speakers.
- On Windows, if the DataLoader hangs or errors, try `num_workers=0`.

## Shape flow (channels through the network)

For one batch of word clips at 64 x 128 (the cache size). `T` is the number of frames in
the longest word in the batch; time is never downsampled.

| Layer | Filters | Output (B, C, T, H, W) |
|---|---|---|
| Input (grayscale cache) | — | B, 1, T, 64, 128 |
| conv1 + BN + ReLU | 32 filters, 3x5x5, stride (1,2,2) | B, 32, T, 32, 64 |
| pool1 | 1x2x2 | B, 32, T, 16, 32 |
| conv2 + BN + ReLU | 64 filters, 3x5x5 | B, 64, T, 16, 32 |
| pool2 | 1x2x2 | B, 64, T, 8, 16 |
| conv3 + BN + ReLU | 96 filters, 3x3x3 | B, 96, T, 8, 16 |
| pool3 | 1x2x2 | B, 96, T, 4, 8 |

Then one of two heads (this comparison is RQ3):

- **Flatten space:** reshape to (B, 96·4·8 = 3072, T), masked average over real
  frames → (B, 3072) → Linear → (B, 51)
- **Global average over space:** average H and W → (B, 96, T), masked average over
  real frames → (B, 96) → Linear → (B, 51)

Masked average over time, using `lengths` from the loader:

```python
m = time_mask(lengths, feat.shape[-1])                # (B, T)
pooled = (feat * m[:, None]).sum(-1) / lengths[:, None]
```

Max vs average pooling does not change any of these shapes. With the `--rgb`
cache only conv1's input channels change (1 → 3). Without resizing (80 x 160 input),
the last map is 5 x 10, so the flatten head gets 96·5·10 = 4800 features.

## Data sources

- M. Cooke, J. Barker, S. Cunningham, and X. Shao, "An audio-visual corpus for speech
  perception and automatic speech recognition," *J. Acoust. Soc. Am.*, 120(5),
  2421–2424, 2006.
- SilentSpeak, "Enhanced GRID Corpus with Lip Landmark Coordinates," Hugging Face
  dataset `SilentSpeak/EGCLLC` (CC BY 4.0). Lip crops come from the LipNet-PyTorch
  preprocessing (VIPL-Audio-Visual-Speech-Understanding/LipNet-PyTorch on GitHub).

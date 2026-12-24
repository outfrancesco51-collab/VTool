# vtool-vision-1 (VTool 6.5.1.0)

Custom vision stack that **adds** Machine Learning + Deep RL on top of the existing ensemble RL path (dual stack — nothing is removed).

## What it does

- Subject / scene / object analysis on frames and stills
- Multi-cue reverse image ranking
- Up to **200** candidate matches with calibrated confidence
- Fusion: classic ensemble RL + ML ranker + Deep RL policy head

## What it never does

- Facial recognition
- Person identification
- Building identity databases

Face *presence* may be reported as a binary scene cue only.

## API sketch

```bash
python -m vtool vision search path/to/frame.png --max 200
python -m vtool vision analyze path/to/photo.jpg
```

HTTP (local):

- `POST /api/v2/vision/analyze`
- `POST /api/v2/vision/search` with `max_matches <= 200`

## Relation to public reverse-image tools

Public multi-source reverse-image workflows (e.g. style of sherlocksearch.com) inspired the **ranking breadth** (many candidates, multi-cue). VTool stays **local-first**, open-source, and strictly non-identifying.

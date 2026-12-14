# Xiaomi Wearable Sleep Dataset Card

**CS 441 Final Project**

## Source and processing

This private dataset contains overnight heart-rate measurements and wearable-estimated sleep stages from one team member using a Xiaomi Mi Band 7 and Mi Band 10. We extracted both signals from two SQLite databases and aligned them on a one-minute timeline. The four labels are **Wake, Light, Deep, and REM**. We included nights with REM annotations in the four-stage experiments.

The models use relative BPM (current BPM minus the nightly median), the change in BPM from five minutes earlier, and a heart-rate observation flag. Minutes with missing heart rate stay in the timeline.

## Data splits

Nights were split chronologically within each device. Earlier nights supplied calibration data and missingness patterns. Later nights were held out for evaluation. The 10-, 30-, and 50-night calibration sets were drawn from the earlier pool.

| Device | Earlier nights | Later test nights | Main test minutes |
|---|---:|---:|---:|
| Mi Band 7 | 691 | 173 | 61,996 |
| Mi Band 10 | 295 | 74 | 23,848 |
| **Total** | **986** | **247** | **85,844** |

The 247 later nights contain 105,364 labeled minutes in total. The main evaluation uses the 85,844 minutes that meet the heart-rate coverage criteria.

## Intended use, limitations, and access

The dataset supports research on cross-device transfer and personalization for one wearer. Scores measure agreement with Xiaomi's sleep-stage estimates. No simultaneous polysomnography (PSG) recordings are available, and generalization to other wearers has not been tested. Wake is rare, so we report per-stage metrics alongside overall scores.

The raw SQLite files and per-night records are private. This card shares aggregate counts, and the project notebooks document the processing and splits. Reproducing the exact Xiaomi results requires access to the private records.

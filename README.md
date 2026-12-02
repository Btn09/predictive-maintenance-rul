# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

**English** | [Türkçe](README.tr.md)

A system that predicts **how many cycles are left before failure** (RUL, remaining useful life) from aircraft engine sensor
data, and decides **when to do maintenance** based on that prediction.

Classic maintenance is done either when the engine breaks (expensive, dangerous) or every X hours (healthy parts are
replaced early too). Predictive maintenance looks at the engine's condition; in this project I compared these strategies by cost.

- A comparison of **LightGBM** (window features) and a **1D-CNN** on all four subsets of C-MAPSS
- Condition-based normalization for multiple flight conditions
- **Maintenance strategy analysis:** predictive vs periodic vs no maintenance, cost per engine
- FastAPI service (sensor history → remaining life + maintenance recommendation), tests, Dockerfile

## Data

The NASA Prognostics Center of Excellence [C-MAPSS](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip)
turbofan engine degradation simulation. Every training engine runs until failure; the records of test engines are cut off
at some point before failure and the remaining life at that moment must be predicted. Of the 21 sensors, the 14 that carry
information were used.

| Subset | Operating conditions | Fault modes | Training engines | Test engines |
| --- | --- | --- | --- | --- |
| FD001 | 1 | 1 | 100 | 100 |
| FD002 | 6 | 1 | 260 | 259 |
| FD003 | 1 | 2 | 100 | 100 |
| FD004 | 6 | 2 | 249 | 248 |

Following the standard approach in the literature, remaining life is capped at 125 cycles: the early life of an engine is
healthy and the sensors show no sign of degradation, so the question "is the remaining life 300 or 250" has no answer then.

## Method

- **Normalization:** in FD002 and FD004, sensor values vary a lot with the flight condition (altitude, speed, throttle).
  I clustered the flight settings into 6 conditions with K-means and standardized separately within each condition.
- **LightGBM:** for each cycle, the last value, mean, standard deviation and slope of each sensor over the last 30 cycles
  (56 features), plus the cycle count and operating condition.
- **1D-CNN:** 3 convolution layers on the raw sensor sequence of the last 30 cycles, trained with 3 different seeds and averaged.
- 20% of the training engines were held out for validation (early stopping); cycles of the same engine were never split
  across both sides.

## Results (test engines)

RMSE (cycles) and the NASA score (which penalizes late predictions, i.e. overestimating the remaining life, more heavily).
Lower is better for both.

| Model | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| **LightGBM** | **14.07** / 275 | **25.02** / 6,132 | **13.56** / 281 | **26.01** / 4,627 |
| 1D-CNN | 15.82 / 444 | 27.46 / 9,927 | 15.56 / 432 | 28.35 / 5,668 |
| Average | 14.25 / 298 | 25.82 / 7,342 | 13.79 / 295 | 26.68 / 4,719 |
| *LSTM (Zheng et al., 2017)* | *16.14* | *24.49* | *16.18* | *28.17* |
| *Deep CNN (Li et al., 2018)* | *12.61* | *22.36* | *12.64* | *23.31* |

- LightGBM is better than the CNN on all four subsets and trains in under 0.5 seconds (CNN: 9-18 seconds). Hand-crafted
  window features (slope, variability) turned out more effective at this data size than what the deep network learned itself.
- Compared with the literature, it beats the 2017 LSTM on the single-condition subsets and is 1-3 RMSE behind the 2018 deep CNN.
- The multi-condition subsets (FD002, FD004) are clearly harder; without condition-based normalization the error is much higher.

![test predictions](reports/figures/test_tahminleri.png)

![engine life](reports/figures/motor_omru.png)

## Maintenance decision

A strategy can only be tested by following an engine until it fails, but the test engines' records stop before failure.
So I produced **cross-validated predictions** over the full life of FD001's 100 training engines: the engines were split
into 5 groups and each group was predicted by a model trained on the other 4 (RMSE of these predictions: 12.0). Strategy
thresholds were chosen the same way, for each group on the other groups.

Cost assumptions (relative): unplanned failure 100, planned maintenance 20, each cycle of life left unused at maintenance 0.1.

| Strategy | Cost per engine | Failures | Average wasted life |
| --- | --- | --- | --- |
| No maintenance (replace when broken) | 100.0 | 100 / 100 | |
| Periodic (every ~127 cycles) | 28.6 | 1 / 100 | 78.8 cycles |
| **Predictive** (when prediction ≤ 11 cycles) | **21.8** | 1 / 100 | 10.1 cycles |
| Perfect information (theoretical lower bound) | 20.1 | 0 / 100 | 1.0 cycles |

Predictive maintenance lowers the cost per engine by 24% compared to periodic maintenance, closing 80% of the gap to the best
achievable case. The real gain is in wasted life: with periodic maintenance parts are replaced 79 cycles early on average,
with predictive maintenance 10 cycles early. In both strategies, one engine out of 100 failed before maintenance.

![maintenance strategies](reports/figures/bakim_stratejileri.png)

## API

```bash
uvicorn api.app:app      # http://127.0.0.1:8000/docs
```

| Endpoint | Description |
| --- | --- |
| `GET /saglik` | Service status, maintenance threshold, expected sensors |
| `POST /motor` | Sensor readings in cycle order → remaining life, status, predictions for the last 10 cycles |

Statuses: `sağlıklı` (healthy, > 80 cycles), `izlenmeli` (monitor, 30-80), `bakım planla` (schedule maintenance, 11-30),
`hemen bakım` (maintain now, ≤ 11). Response for a test engine 7 cycles before failure:

```json
{"kalan_omur": 9.0, "durum": "hemen bakım", "bakim_esigi": 11,
 "son_10_dongu_tahmini": [16.5, 14.5, 13.8, 13.1, 12.8, 12.1, 11.4, 10.8, 10.5, 9.0]}
```

With Docker:

```bash
docker build -t predictive-maintenance-rul .
docker run -p 8000:8000 predictive-maintenance-rul
```

## Running

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Download the zip from the link above and extract `CMAPSSData.zip` from it into `data/cmapss/`.

```bash
python -m src.egit       # 4 subsets, LightGBM and CNN, test results
python -m src.bakim      # maintenance strategy analysis and service threshold
pytest
```

## Project structure

```
src/
  veri.py          loading, RUL labels, condition-based normalization, per-engine split
  ozellikler.py    window features (LightGBM) and sequences (CNN)
  cnn.py           1D-CNN
  metrikler.py     RMSE, NASA score
  egit.py          training and test comparison
  bakim.py         cross-validated predictions, maintenance strategies, cost
  cikarim.py       single engine prediction (for the API)
api/app.py         FastAPI service
tests/             API tests
models/            FD001 LightGBM, CNN weights, normalizer, maintenance threshold
reports/           results and figures
```

## Limitations

- The data is simulated; real engines bring extra challenges such as sensor noise, missing data and maintenance history.
- The service only uses the FD001 model (single operating condition, single fault mode).
- Predictions are a single number; a confidence interval for failure risk (e.g. quantile regression) would make the
  maintenance decision more robust.
- The cost ratios are assumptions; in practice they should be set from the airline's maintenance and failure costs.

## References

- A. Saxena, K. Goebel, D. Simon, N. Eklund. *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* PHM 2008.
- S. Zheng et al. *Long Short-Term Memory Network for Remaining Useful Life Estimation.* IEEE ICPHM 2017.
- X. Li, Q. Ding, J.-Q. Sun. *Remaining Useful Life Estimation in Prognostics Using Deep Convolution Neural Networks.* Reliability Engineering & System Safety, 2018.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning

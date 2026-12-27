# Turbosense: turbofan remaining useful life

[![ci](https://github.com/Theavinash02/Turbosense/actions/workflows/ci.yml/badge.svg)](https://github.com/Theavinash02/Turbosense/actions/workflows/ci.yml)
[![Demo on Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/theavinash02/turbosense)

Predicts how many flight cycles a jet engine has left before failure from its sensor history, and raises an alarm
when the engine drifts from its own healthy state. Trained on NASA's C-MAPSS simulated engines.

**Live demo:** [huggingface.co/spaces/theavinash02/turbosense](https://huggingface.co/spaces/theavinash02/turbosense)

Built with PyTorch, LightGBM, pandas, FastAPI and Gradio.

## How it works

1. **Label:** cycles left until failure, capped at 125, because early readings say nothing about distant failure.
2. **Split:** whole engines are held out, never single rows. On FD001 a random row split reports 9.75 cycles of
   error for a model that scores 15.83 on unseen engines.
3. **Scale:** each sensor is standardised within its operating condition (altitude, speed, throttle).
4. **Predict:** a 2-layer LSTM reads the last 30 cycles of 14 sensors. LightGBM on rolling statistics is the baseline.
5. **Monitor:** a separate check measures how far the sensors have moved from the engine's first 20 cycles
   (Mahalanobis distance) and alarms after five cycles in a row above a threshold.

## Results

Test RMSE in cycles, with true remaining life capped at 125. LSTM is the mean of 3 seeds ± one standard deviation.

| Subset | Conditions / fault modes | Test engines | LightGBM | LSTM |
| --- | --- | --- | --- | --- |
| FD001 | 1 / 1 | 100 | 15.88 | 14.40 ± 0.23 |
| FD002 | 6 / 1 | 259 | 15.78 | 14.29 ± 0.26 |
| FD003 | 1 / 2 | 100 | 17.37 | 14.65 ± 0.59 |
| FD004 | 6 / 2 | 248 | 18.01 | 14.52 ± 0.44 |

- **Scaling matters most.** With one global scaler instead of one per condition, FD004 error rises from 14.52 to 19.28.
- **Broad training data transfers.** The FD004 model scores 14.3 to 16.4 on all four test sets. The FD001 model
  scores 46.2 on FD004. This is why the API and the demo use the FD004 model.
- **The monitor** caught every held-out engine, a median of 64.5 to 76.5 cycles before failure. 0% to 10% of engines
  got an alarm while still healthy.

All tables are in [reports/results.md](reports/results.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[train,api,dev]"
rul all          # download data, train, fit monitors, transfer test (~16 min on CPU)
pytest -q        # uses synthetic engines, no download needed
```

Settings are in [configs/default.yaml](configs/default.yaml). The FD004 models are committed, so the API and the demo
work without training.

**API**

```bash
rul serve        # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/request.json
```

It returns the predicted cycles left, the spread across the 3 seeds and the monitor's alarm
([example](examples/response.json)).

**Demo**

```bash
pip install -r space/requirements.txt gradio
python space/app.py    # http://127.0.0.1:7860
```

To update the live demo, upload the app together with the code, models and settings it uses:

```bash
hf upload theavinash02/turbosense space . --repo-type space
hf upload theavinash02/turbosense src/rul rul --repo-type space
hf upload theavinash02/turbosense models/FD004_condition models/FD004_condition --repo-type space
hf upload theavinash02/turbosense configs configs --repo-type space
```

## Limitations

- C-MAPSS is simulated. Real fleets have missing sensors, maintenance events and changing conditions.
- Predictions stop at 125 cycles, and there is no uncertainty interval.
- The monitor's threshold is fitted on cycles with at least 125 left, so it needs engines with a known failure date.
  It also needs each engine's history from its first cycle.

## Data and license

NASA C-MAPSS turbofan degradation simulation (Saxena et al., PHM08, 2008). `rul download` fetches it; only the FD004
test engines are committed, for the demo. Code: MIT, see [LICENSE](LICENSE).

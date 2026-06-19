# EV Charging Demand Forecast

UrbanEV charging-station data를 이용해 station-hour 단위의 `volume`과 `occupancy_mean_rate`를 예측하는 실험 저장소입니다. 공개 저장소에는 코드, 설정, 재현 스크립트만 포함하고 원본 데이터, 전처리 산출물, 모델, 결과표, 그림은 포함하지 않습니다.

## What Is Tracked

- `forecasting/`, `models/`: 학습/평가 공통 코드
- `scripts/data/`: 전처리 및 feature store 생성 코드
- `scripts/training/`: 실험 실행 코드
- `scripts/analysis/`: 검증 결과 집계/진단 코드
- `scripts/reproduce/`: 공개 재현용 실행 스크립트
- `configs/`: 전처리별 base config와 모델 config
- `experiments/`: 실험별 기존 실행 wrapper와 config

다음 항목은 git에 올리지 않습니다.

- `data/`: raw data, split config, processed feature store
- `outputs/`: 모델, 예측값, metric, figure, markdown report
- `notebooks/`, `venv/`, `*.parquet`, `*.pkl`, 이미지 파일
- 루트 `README.md`를 제외한 모든 `*.md`

## Environment

Python 3.11 기준으로 실행했습니다.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`PYTHON_BIN`을 지정하면 재현 스크립트가 해당 Python을 사용합니다.

```bash
PYTHON_BIN=./venv/bin/python bash scripts/reproduce/00_preprocess.sh
```

## Required Raw Data Layout

원본 데이터는 직접 받아서 아래 구조로 배치해야 합니다. 이 디렉터리는 `.gitignore`에 의해 커밋되지 않습니다.

```text
data/raw/
  urbanev/
    station_information.csv
    pile_rated_power.csv
    station_distance.csv
    charge_5min/
      {station_id}.csv
  weather/
    weather_central.csv
  reference/
    paper_station_info.csv
  spatial/
    poi.csv
    shenzhen_districts/
      Shenzhen.shp
      Shenzhen.shx
      Shenzhen.dbf
```

핵심 전처리와 exp1-3은 `urbanev`, `weather/weather_central.csv`, `reference/paper_station_info.csv`가 필요합니다. spatial 파일은 공간 feature 실험을 확장할 때 사용합니다.

## Reproduce

전체 파이프라인을 처음부터 실행하려면:

```bash
bash scripts/reproduce/run_all.sh
```

단계별 실행:

```bash
bash scripts/reproduce/00_preprocess.sh
bash scripts/reproduce/01_exp01_baseline_matrix.sh
bash scripts/reproduce/02_exp02_volume_tail.sh
bash scripts/reproduce/03_exp02_occupancy_weighted.sh
bash scripts/reproduce/04_exp03_segmented_lgbm.sh
bash scripts/reproduce/05_final_test.sh
```

빠른 smoke test가 필요하면 전처리 단계에서 station 수를 제한할 수 있습니다.

```bash
LIMIT_STATIONS=50 bash scripts/reproduce/00_preprocess.sh
```

## Pipeline

`00_preprocess.sh`는 legacy 경로를 만들지 않고 공통 feature store를 한 번 생성합니다.

- split config 작성: `data/splits/feb2023_holdout/split_config.json`
- AS-IS train feature store 생성
- TO-BE train/validation/test feature store 생성
- exp03 segmented LGBM용 station membership CSV 생성

기본 기간:

- train/pre-test: `2022-09-01` 이상, `2023-02-01` 미만
- final test: `2023-02-01` 이상, `2023-03-01` 미만

## Experiments

Exp01 baseline matrix:

- targets: `volume`, `occupancy_mean_rate`
- horizons: `1, 3, 6, 12, 24`
- preprocessors: `as_is`, `to_be`
- models: ARX/Ridge, LightGBM, XGBoost
- output: `outputs/experiments/{volume,occupancy_mean_rate}/...`

Exp02 volume:

- TO-BE LightGBM 기반
- peak-memory feature store와 target-tail sample weighting 사용
- output: `outputs/experiments/volume/horizon*/to_be_lgbm_peak_weighted_v1/`

Exp02 occupancy:

- TO-BE LightGBM 기반
- occupancy target quantile sample weighting 사용
- output: `outputs/experiments/02_occupancy_weighted_lgbm/occupancy_mean_rate/`

Exp03 segmented LGBM:

- station-level profile로 segment membership 생성
- volume segment column: `demand_vol_2x2`
- occupancy segment column: `occ_cv_2x2`
- output: `outputs/experiments/03_segmented_lgbm/`

Final test:

- exp03 segmented LGBM의 best parameter를 사용
- test 이전 전체 pre-test data로 segment별 모델 재학습
- Feb 2023 test set에 대해 `horizon x target` 예측
- 비교 baseline:
  - `station_hour_mean`: test 관측 이전 데이터에서 station별 target hour 평균
  - `global_hour_mean`: test 관측 이전 데이터에서 전체 station의 target hour 평균
- output: `outputs/experiments/final_test/exp03_segmented_lgbm/`

## Output Structure

재현 실행 후 생성되는 주요 산출물 구조입니다.

```text
data/
  splits/feb2023_holdout/
  experiments/feb2023_holdout/
    train/
      as_is/
      to_be/
    validation/
      as_is/
      to_be/
    test/
      to_be/
    segments/

outputs/
  all_station_best_candidate_membership.csv
  occupancy_segmentation_membership.csv
  experiments/
    runs/
    volume/
    occupancy_mean_rate/
    03_segmented_lgbm/
    final_test/exp03_segmented_lgbm/
```

최종 제출/보고서 작성 시에는 `outputs/experiments/**/status.csv`, `summary_all_horizons.csv`, `metrics/*.csv`, final test의 `overall_metrics.csv`, `segment_metrics.csv`를 사용하면 됩니다.

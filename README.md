# Ball-by-Ball Cricket Win Prediction

**After every delivery of a run chase, how likely is the chasing team to win?**

A big data pipeline over the complete [Cricsheet](https://cricsheet.org) ball-by-ball dataset (22,818 matches,
11.5 million deliveries). It is built on Hadoop, Hive and Spark and served through an interactive Streamlit dashboard.

### 🔗 [Live dashboard: cricket-winprob-bigdata.streamlit.app](https://cricket-winprob-bigdata.streamlit.app)

[![CI](https://github.com/vkamboj07/ball-by-ball-win-prediction-cricksheet/actions/workflows/ci.yml/badge.svg)](https://github.com/vkamboj07/ball-by-ball-win-prediction-cricksheet/actions/workflows/ci.yml)
![Spark](https://img.shields.io/badge/Spark-3.1.1-E25A1C?logo=apachespark&logoColor=white)
![Hadoop](https://img.shields.io/badge/Hadoop-3.2.1-66CCFF?logo=apachehadoop&logoColor=black)
![Hive](https://img.shields.io/badge/Hive-2.3.2-FDEE21?logo=apachehive&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)

---

## What it does

- **Win probability after every ball** of 17,711 limited-overs run chases (2.57M scored deliveries).
- **Win Probability Added (WPA)**: how much each delivery swung the match, so the turning points stand out.
- **Bowler economy and dot-ball rate by phase** (powerplay, middle and death overs) from a Hadoop MapReduce job.
- **Batter vs bowler matchups** with sample-size reliability tiers, so 8-ball "rivalries" aren't over-read.
- **What-if simulator**: set a chase situation and see the win chance.

## My contributions

I owned the infrastructure and data-engineering half of the pipeline:

- **Cluster:** set up the 10-container Hadoop/Hive/Spark cluster in Docker Compose. I fixed the YARN configuration
  that stopped MapReduce from running at all (a missing shuffle service, and too little NodeManager memory for the
  reduce stage), and built custom images that add the Python and numpy the jobs need.
- **HDFS ingestion:** classified and uploaded 22,818 match files, split into limited-overs and Test matches, and
  verified the upload by count.
- **PySpark ETL:** flattened deeply nested match JSON into ball-by-ball Parquet (11.5M deliveries) with explicit
  schemas, partitioned by format. I traced and fixed a silent data loss: rain-adjusted targets such as `43.4` overs
  were read as integers, which dropped 158 matches.
- **Feature engineering:** built the match-state features (required rate, resources left, momentum) and rolling player
  form with Spark window functions. The window ends at the previous match (`rowsBetween(-10, -1)`) so no match leaks
  into its own features. I verified the history features against a brute-force recomputation and fixed ball counts
  for The Hundred's 5-ball overs.
- **Deployment:** packaged the dashboard for hosting. I compressed 480 MB of exported results into 63 MB of Parquet
  read one match at a time, added the Docker image, wrote the CI workflow, and deployed it to Streamlit Community
  Cloud.

## Results

Evaluated on **1,201,560 held-out deliveries** from the 2021/22 season onward. The split is by date, so the models
never see the future.

| Model | AUC | Brier | Log-Loss | ECE |
|---|---|---|---|---|
| Logistic Regression | **0.9172** | **0.1170** | **0.3629** | **0.0106** |
| Gradient-Boosted Trees | 0.9158 | 0.1183 | 0.3670 | 0.0154 |
| Random Forest | 0.9083 | 0.1245 | 0.3921 | 0.0333 |

**What we learned**
- **A simple model is enough here.** Logistic regression matches gradient-boosted trees: features such as the
  required rate and resources left already capture the non-linearity.
- **Missing context caused the bias.** The models over-predicted chases in women's cricket. The cause was that no
  feature said whether a match was men's or women's, or international or club, while women's matches doubled their
  share of rows in later seasons. Adding `is_female` and `is_international` cut that gap by about 60%.
- **Chase pressure dominates.** Group permutation importance: scrambling the required-rate features takes AUC from
  0.92 to about 0.54. Recent momentum adds almost nothing once the match state is known.
- **Verification beat exit codes.** Reconciling the MapReduce output against the raw files found matches that
  Spark had silently dropped (rain-adjusted targets such as `43.4` overs read as integers). The Hundred's 5-ball
  overs had also been counted as 6-ball overs.

## Architecture

```mermaid
flowchart LR
    A[Cricsheet JSON<br/>22,818 matches] --> B[HDFS]
    B --> C[PySpark ETL<br/>nested JSON to Parquet]
    C --> D[Hadoop Streaming MapReduce<br/>bowler economy by phase]
    C --> E[Hive<br/>external tables]
    C --> F[Spark features<br/>match state, rolling form]
    F --> G[Spark MLlib<br/>GBT, LR, RF]
    G --> H[Isotonic calibration<br/>+ WPA]
    D --> E
    H --> E
    E --> I[Parquet snapshots]
    I --> J[Streamlit dashboard]
```

A 10-container Docker Compose cluster: NameNode, DataNode, ResourceManager, NodeManager, History Server, Spark
master and worker, HiveServer2, the Hive metastore and its PostgreSQL database.

**Leakage guards.** The train/test split is chronological. Rolling player form uses `rowsBetween(-10, -1)`, so a
match never feeds its own average. Rain-interrupted chases, whose targets were set after the fact, are kept out of
training. Every history feature was checked against a brute-force recomputation.

## Run it

**Dashboard only** (no cluster needed; it reads the Parquet snapshots in `dashboard/data/`):

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

**With Docker:**

```bash
docker build -f dashboard/Dockerfile -t cricket-dashboard .
docker run --rm -p 8501:8501 cricket-dashboard
```

**Full pipeline** (needs Docker and about 10 GB of RAM, plus the Cricsheet `all_json.zip` extracted to `data/raw/`):

```bash
docker compose up -d --build
```

Then run the stages in order as described in [`docs/RUNNING.md`](docs/RUNNING.md). UIs: HDFS on `:9870`, YARN on
`:8088`, Spark on `:8080`.

**Tests**

```bash
python -m unittest tests.test_dashboard_snapshots tests.test_cricket_pipeline -v
```

## Repository layout

| Path | Contents |
|---|---|
| `hdfs_scripts/` | Create HDFS directories, classify and upload the raw files, verify the upload |
| `etl/` | PySpark flattening of the nested match JSON into ball-by-ball Parquet |
| `mapreduce/` | Hadoop Streaming mapper and reducer (bowler economy and dot balls by phase), plus a Spark cross-check |
| `hive/` | External table DDL for every pipeline output |
| `features/` | Match state, rolling player form, the training table, matchups, opponent and venue features |
| `ml/` | Training, scoring, calibration, WPA, model comparison, feature importance |
| `dashboard/` | Streamlit app, data access layer, offline what-if model, Parquet snapshots |
| `backend/` | FastAPI service over the same data functions |
| `tests/` | Unit and integration tests (no Spark needed) |
| `notebooks/` | A pandas and scikit-learn walk-through of the pipeline on a sample |

## Limitations

- The hosted dashboard serves results exported from the cluster. It does not run Hadoop or Spark live.
- Rain-shortened matches keep full-length phase boundaries, which is an approximation.
- Hyperparameters were not tuned. A validated GBT tuning might overtake logistic regression.
- Matchup records are descriptive, not predictive: most batter-bowler pairs have fewer than 12 balls.

## Acknowledgements

Built as a team project with **Samaira** (dashboard, API and testing) and **Harsha** (MapReduce, Hive and the ML
models).

## Data

Ball-by-ball data from [Cricsheet](https://cricsheet.org), made available under the Open Data Commons
Attribution License. The raw files are not included in this repository.

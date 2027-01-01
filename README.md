# Electricity theft detection

A neural network that ranks electricity meters by theft risk, so inspectors can check the most suspicious ones first. The model only recommends a visit. A person decides.

![3D town of test meters: house height is the risk score](docs/demo.gif)

[Watch the 67-second demo video](docs/demo_video.mp4)

## Results

Measured on 6,356 test customers (542 thieves) that no model saw in training. Cost counts 5 for a missed thief and 1 for a wasted inspection. Inspecting nobody costs 2,710.

| Model | ROC-AUC | Cost | Thieves found in 636 inspections |
|---|---|---|---|
| Random visits | 0.50 | | about 54 |
| Logistic regression | 0.752 | 2,325 | 174 |
| 1-D CNN on raw daily readings | 0.790 | 2,006 | 226 |
| Feed-forward network (47-64-32-1) | 0.801 | 1,999 | 230 |
| Random forest | 0.807 | 1,911 | 238 |
| Random forest + network + CNN | **0.830** | **1,864** | **249** |

The random forest and the feed-forward network are statistically tied on cost.

Accuracy is not the main metric here. Only 8.5% of customers are thieves, so a model that calls everyone honest is 91.5% accurate and catches nobody.

## What is in the project

- **Data:** 42,372 customers with 1,034 days of readings each, split 70/15/15 before any fitting to avoid leakage
- **Features:** 34 monthly averages and 13 behaviour features such as irregularity, missing readings and sudden drops
- **Threshold:** 0.615, chosen on validation data for the lowest cost instead of the default 0.5
- **Explainability:** permutation importance, and reasons for each flagged meter
- **Fairness:** honest customers with poor meter data were wrongly flagged 12.8% of the time, against 8.3% for others. Separate thresholds bring this to 10.4% and 9.5%, and cost moves from 1,999 to 2,001
- **Dashboard:** live scan, 3D meter town, a meter tester that runs the network in the browser, and a threshold simulator

![Meter tester](docs/tester.png)

## Try it

**Dashboard only:** download `dashboard/inspector_dashboard.html` and open it in a browser. It works offline.

**Google Colab:** upload `colab_run.ipynb` and choose *Runtime > Run all*. The data downloads by itself.

**On your computer:** train the models live, then open the dashboard of that run.

```bash
pip install -r requirements.txt
```

```bash
python run_live.py
```

Then open `http://localhost:8000`. The first start downloads the dataset, about 50 MB.

## Files

| Path | Content |
|---|---|
| `electricity_theft_ccp.ipynb` | Full analysis with outputs |
| `colab_run.ipynb` | The same project, ready for Colab |
| `run_live.py`, `live/` | Local training server and pipeline |
| `dashboard/` | Dashboard, 3D scenes and build script |
| `models/` | Trained networks and preprocessing pipeline |
| `MODEL_CARD.md` | Intended use, performance and limits |

## Limits

- The data comes from China (2014 to 2016). The model needs local data and a pilot before any real use in Pakistan.
- Among the 25% of customers who use the least electricity, only 3% of thieves are caught.
- A hook placed before the meter does not appear in meter readings, so the model cannot see it directly.
- Labels may reflect where inspectors looked, not all theft.

## Credits

- Dataset: State Grid Corporation of China, from [henryRDlab/ElectricityTheftDetection](https://github.com/henryRDlab/ElectricityTheftDetection). It is not included here.
- Z. Zheng et al., "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids", IEEE Transactions on Industrial Informatics, 2018.
- 3D views use [three.js](https://threejs.org) (MIT licence, see `dashboard/three.LICENSE.txt`).

Made by M Ahmed Khan, BS Artificial Intelligence, NASTP Institute of Information Technology, as a machine learning course project. Built with help from an AI assistant.

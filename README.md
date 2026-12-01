# ComplainSense

Complaint categorisation, priority prediction and urgency weighted routing for campus complaint management.

ComplainSense reads a short student complaint once, predicts its category and its urgency with a single BiLSTM attention model, and routes it straight to the responsible office through an Urgency Weighted Routing (UWR) module.

![ComplainSense workflow](assets/architecture.png)

## Highlights

- One shared encoder predicts six categories and three priority levels, matching separate models while using about half the parameters (323,209 vs 645,257).
- UWR lowers simulated mean resolution time from 59.2 to 36.9 hours (37.7% less), and from 28.0 to 11.9 hours for high priority complaints.
- Leakage free evaluation: no sentence is shared between train and test, label noise caps achievable accuracy, and train and test scores are reported side by side.
- Fully reproducible: one seed, one command, identical numbers.

## Results

Held out test set of 780 complaints. Values in percent. Train, Test and F1 refer to category prediction; Priority is priority accuracy.

| Model | Train | Test | F1 | Priority |
|---|---:|---:|---:|---:|
| Naive Bayes | 94.26 | 91.41 | 91.44 | 85.77 |
| SVM | 94.58 | 91.92 | 91.95 | 85.77 |
| Random Forest | 100.00 | 92.05 | 92.06 | 85.51 |
| LSTM | 94.39 | 91.79 | 91.81 | 86.79 |
| BiLSTM | 94.39 | 91.67 | 91.68 | 85.64 |
| Dual BiLSTM | 94.42 | 91.67 | 91.69 | 86.67 |
| **ComplainSense** | 94.23 | 91.79 | 91.82 | 86.54 |

Five fold cross validation of ComplainSense: category accuracy 93.21 ± 1.44, priority accuracy 86.59 ± 1.21.

![Results summary](results/figures/results_summary.png)

## Repository structure

```
ComplainSense/
├── assets/
│   └── architecture.png
├── data/
│   └── complaints.csv
├── notebooks/
│   └── complainsense_experiments.ipynb
├── results/
│   ├── figures/
│   └── metrics.json
├── src/
│   └── complainsense/
│       ├── __init__.py
│       ├── __main__.py
│       ├── baselines.py
│       ├── config.py
│       ├── data.py
│       ├── experiments.py
│       ├── metrics.py
│       ├── models.py
│       ├── plots.py
│       └── routing.py
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/dipkhastagir/ComplainSense.git
cd ComplainSense
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Reproducing the results

Run every experiment from the command line:

```bash
python -m complainsense --output results
```

Or open the notebook, which walks through each experiment with tables and plots:

```bash
jupyter notebook notebooks/complainsense_experiments.ipynb
```

A full run takes about ten minutes on a laptop CPU and writes `results/metrics.json` and the figures in `results/figures/`.

## Method

**Dataset.** 3,900 unique complaints across Academic, Infrastructure, Administrative, Hostel, Library and Health. Each complaint joins a category specific subject with a problem phrase shared by every category. A quarter of samples drop the distinctive subject word, about 6% of category labels and 12% of priority labels are reassigned at random, and the data is split 80:20 with no overlap.

**Model.** Texts are pre padded to 40 tokens and embedded in 64 dimensions. A BiLSTM with 64 units per direction is followed by four head self attention, a residual connection and layer normalisation. Global max pooling feeds a six class category head and a three class priority head, trained jointly with loss weights of 0.7 and 0.3, dropout, L2 regularisation and early stopping.

**Routing.** UWR maps each predicted category and priority pair to one of 18 department queues. The simulation assumes a 24 hour manual triage wait, service times of 4, 24 and 72 hours for High, Medium and Low queues, and a 24 hour penalty when a complaint is sent to the wrong category. These values live in `src/complainsense/config.py` and can be changed to match a real institution.

## Limitations

The dataset is synthetic, high priority recall is 78.67%, and the routing gains depend on the assumed service times. Validation on real complaint data is the next step.

## License

Released under the MIT License. See [LICENSE](LICENSE).

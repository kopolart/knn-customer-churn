# Contributing

Thanks for taking a look at this project. Bug reports, ideas and pull requests
are welcome.

## Reporting an issue

Please include:

- what you ran (command or notebook cell),
- the full traceback,
- your Python and scikit-learn versions (`python -c "import sklearn; print(sklearn.__version__)"`).

## Local development

```bash
git clone https://github.com/kopolart/knn-customer-churn.git
cd knn-customer-churn
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python train.py          # rebuild metrics, figures and the model
python predict.py        # score the bundled dataset
```

## Pull requests

1. Keep changes focused -- one topic per pull request.
2. Run `python train.py` and `python predict.py` before opening the PR; the CI
   workflow runs exactly these two commands on Python 3.10 and 3.12.
3. If you change the model or the preprocessing, update the numbers in
   `README.md` to match the new `reports/results.json`.
4. Follow PEP 8 and keep the docstrings descriptive.

## Data

The bundled CSV is a synthetic teaching dataset. Do not commit personal or
customer-identifiable data to this repository.
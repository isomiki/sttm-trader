# STTM: an efficient approach to estimating news impact on stock movement direction

Article link:
https://peerj.com/articles/cs-1156/

This repo contains code for the article. It includes some limited data as well.

- `core/` contains all python code and scripts.

- `core/lib/unused/` contains some unused original code from the paper authors.

- `data/raw/` contains raw news and market series data. Not included. Place your raw data here.

Expected data structure:

```
news
├── kommersant
├── 2016-01-01
│   ├── 0001__2016-01-01.txt
│   ├── 0002__2016-01-01.txt
│   ├── 0003__2016-01-01.txt
│   └── 0004__2016-01-01.txt
...
├── 2016-01-02
├── 2016-01-04
...
```

```
market_series
├── AFKS.xlsx
├── AFLT.xlsx
├── ALRS.xlsx
...
```

Inside `data/` the bash script `fix_file_names` renames the news files to pad their sequence numbers for correct
sorting.

Other directories will be created in `data/` during runtime.

## How to run it:

1. **Setup**

   #### Python

   - Install python and pip.

   - Then create a virtual python environment inside this project:

      `python3.9 -m venv .venv`

      Note: the project was made using Python 3.9, but using any `python3` should also work.

   - Activate the virtual environment:

      `source .venv/bin/activate`

   - Install requirements:

      `pip install -r requirements.txt`

   #### MyStem

   - Download Yandex MyStem for your system. Download link: https://yandex.ru/dev/mystem/

   - Place it in `core/lib/` and name it `mystem`.

   - On Linux/macOS make sure to mark it executable: `chmod +x mystem`. 


2. **Config**

   Open `core/config.py` and define your training years range, depending on your data.
   The system will automatically find the dates with overlapping news and market data.


3. **Training**

   Run the training scripts. Just run them in sequence and check if the data they generate seems clean or malformed.

   - `python -m core.run_news_preprocessing` processes your news data and stores output in `data/preprocessed_news/`.

   - `python -m core.run_lda_modeling` builds LDA models and stores output in and `data/models/`.

   - `python -m core.run_sttm_training` builds the STTM index and stores output in a few directories under `data/`.


4. **Testing**

   - Open `core/run_backtest.py` and around the start, configure which training dataset you want to use and on which
   data you want to run the test (change `_TRAINED_DATASET_START_YEAR`, `_TRAINED_DATASET_END_YEAR` and `_TEST_YEAR`).

   - `python -m core.run_backtest` runs the backtest and stores data in `data/backtest_results/`. It will also store run logs
   in `logs/`.


5. **Statistics**

   - Open `core/run_results_calc.py` and specify the years from which you want to consider results (edit
   `_RESULTS_YEARS`).

   - `python -m core.run_results_calc` calculates statistics for your results - mean weekly returns, annualized returns,
   z-score and p-value. Output is stored in `data/aggregated_results/`.

---


The original repo published by the authors is [here](https://github.com/hse-scila/-STTM).

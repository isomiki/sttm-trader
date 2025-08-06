from core.lib.sttm_lda import load_sttm_index

_BACKTEST_TICKER = "RTSI"
_TRAINING_YEARS_RANGE = (2021, 2023)
_BACKTEST_YEAR = 2024

def _load_data():
    return []

def _run_sttm_backtest_v1():
    sttm_index, _, aligned_keys = load_sttm_index(_BACKTEST_TICKER, _TRAINING_YEARS_RANGE[0], _TRAINING_YEARS_RANGE[1])

    data = _load_data()

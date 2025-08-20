import asyncio
import logging

from core.config import TRAINING_START_YEAR, TRAINING_END_YEAR
from core.run_lda_modeling import run_lda_modeling
from core.run_news_preprocessing import run_news_preprocessing
from core.run_sttm_training import run_sttm_training

logging.basicConfig(level=logging.INFO)


async def _run_training():
    logging.info(f"Running training for {TRAINING_START_YEAR}-{TRAINING_END_YEAR}")
    preproc_docs, dictionary, bows, time_inds, weekly_keys = run_news_preprocessing()
    lda_model = run_lda_modeling(in_memory=True, dictionary=dictionary, bows=bows)
    await run_sttm_training(in_memory=True,
                            dictionary=dictionary,
                            bows=bows,
                            time_inds=time_inds,
                            weekly_keys=weekly_keys,
                            lda_model=lda_model)
    logging.info(f"Finished training for {TRAINING_START_YEAR}-{TRAINING_END_YEAR}")


if __name__ == '__main__':
    asyncio.run(_run_training())

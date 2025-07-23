from datetime import date

from gensim import corpora


def build_bows_with_dates(documents: list[tuple[date, list[str]]]) -> tuple[
    corpora.Dictionary, list[tuple[date, list[tuple[int, int]]]]]:
    """
    Create dictionary and BoW corpus with dates from preprocessed lemmatized documents.
    """
    token_lists = [tokens for _, tokens in documents]
    dictionary = corpora.Dictionary(token_lists)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus_with_dates = [(dt, dictionary.doc2bow(tokens)) for dt, tokens in documents]
    return dictionary, corpus_with_dates

"""A forward, point-in-time record of timestamped headlines.

`news.store` is the record, `news.sources` are the fetchers, `news.recorder` is
the always-on loop that joins them. Nothing here trades: Nemo is a data host.
"""

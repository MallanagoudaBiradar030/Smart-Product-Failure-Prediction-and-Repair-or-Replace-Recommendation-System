import pandas as pd
from smartrepair.model import temporal_split

def test_temporal_split_is_ordered_and_disjoint():
    d = pd.DataFrame({"date": pd.date_range("2015-01-01", "2015-12-24"),
                      "fail_7d": 0, "age": 2, "model": "model1"})
    train, valid, test = temporal_split(d)
    assert train.date.max() < valid.date.min()
    assert valid.date.max() < test.date.min()

import numpy as np
import pandas as pd
import pytest

from clustering_analysis import CustomerSegmentation
from data_collector import DataCollector


@pytest.fixture
def sample():
    return DataCollector().load_sample_data()


def test_app_loads_bundled_sample(sample):
    assert {"customer_id", "date", "amount"} <= set(sample.columns)


def test_rfm_groups_by_customer_and_keeps_input(sample):
    before = sample.copy()
    out = CustomerSegmentation().rfm_analysis(sample, n_clusters=3)
    assert len(out["data"]) == sample["customer_id"].nunique()
    pd.testing.assert_frame_equal(sample, before)


@pytest.mark.parametrize("algorithm", ["kmeans", "hierarchical"])
def test_behavioural_clustering_runs(sample, algorithm):
    out = CustomerSegmentation().behavioral_clustering(sample[["amount", "quantity"]], 3, algorithm)
    assert out["algorithm"] == algorithm and out["data"]["Cluster"].nunique() == 3
    assert out["metrics"]["silhouette_score"] != 0


def test_unusable_data_raises_instead_of_random_segments():
    with pytest.raises(ValueError):
        CustomerSegmentation().behavioral_clustering(pd.DataFrame({"name": ["a", "b", "c"]}), 2)


def test_offline_stock_data_is_flagged(monkeypatch):
    collector = DataCollector()
    monkeypatch.setattr(collector, "_fetch_yf", lambda *a: pd.DataFrame())
    assert collector.get_stock_data("AAPL").attrs["synthetic"] is True

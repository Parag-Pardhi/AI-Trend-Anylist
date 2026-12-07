import pandas as pd

from clustering_analysis import CustomerSegmentation


def test_rfm_runs_on_sample_data():
    df = pd.read_csv("data/sample_retail_data.csv")
    out = CustomerSegmentation().rfm_analysis(df, n_clusters=3)
    assert isinstance(out, dict)

"""Generate a reproducible synthetic retail dataset for demos and tests."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1500
df = pd.DataFrame({
    "customer_id": rng.integers(1000, 1300, n),
    "date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 540, n), unit="D"),
    "amount": np.round(rng.gamma(2.0, 45.0, n), 2),
    "quantity": rng.integers(1, 8, n),
})
df.sort_values("date").to_csv("data/sample_retail_data.csv", index=False)
print("wrote data/sample_retail_data.csv", df.shape)

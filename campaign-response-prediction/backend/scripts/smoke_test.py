import requests

BASE = "http://127.0.0.1:8000"
client = {
    "age": 35, "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day": 15, "campaign": 1, "pdays": -1,
    "previous": 0, "poutcome": "unknown"
}
assert requests.get(f"{BASE}/health", timeout=5).status_code == 200
assert requests.get(f"{BASE}/ready", timeout=5).status_code == 200
single = requests.post(f"{BASE}/predict", json=client, timeout=10)
single.raise_for_status()
print("Single:", single.json())
batch = requests.post(f"{BASE}/predict/batch", json={"clients": [client, client]}, timeout=10)
batch.raise_for_status()
print("Batch count:", batch.json()["count"])
print("Smoke tests passed.")

"""Source integrity, schema and features shared by training and serving."""
from hashlib import sha256
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
from urllib.error import URLError
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/churn.csv"
MODEL = ROOT / "models/churn.joblib"
REPORT = ROOT / "reports"
URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
HASH = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
NUM = ["subscription_length", "charge_amount", "seconds_of_use", "frequency_of_use",
       "frequency_of_sms", "distinct_called_numbers", "call_failure"]
CAT = ["complains", "tariff_plan"]
FEATURES = NUM + CAT


def verify(content):
    if sha256(content).hexdigest() != HASH:
        raise ValueError("Unexpected dataset. Review the source before updating the checksum.")


def download():
    try:
        with urlopen(URL, timeout=60) as response:
            archive = response.read()
    except URLError:
        if sys.platform != "win32":
            raise
        # Windows can use its native certificate store when Python TLS fails.
        with TemporaryDirectory() as folder:
            subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            f"Invoke-WebRequest -UseBasicParsing -Uri '{URL}' "
                            "-OutFile uci.zip -TimeoutSec 60 -ErrorAction Stop"],
                           cwd=folder, check=True)
            archive = (Path(folder) / "uci.zip").read_bytes()
    with ZipFile(BytesIO(archive)) as z:
        content = z.read("Customer Churn.csv")
    verify(content)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    CSV.write_bytes(content)


def load():
    verify(CSV.read_bytes())
    frame = pd.read_csv(CSV)
    frame.columns = frame.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    frame = frame.apply(pd.to_numeric, errors="raise")
    for key, allowed in {"churn": [0, 1], "complains": [0, 1], "tariff_plan": [1, 2]}.items():
        if not frame[key].dropna().isin(allowed).all():
            raise ValueError(key)
    if frame.churn.isna().any() or (frame[NUM] < 0).any().any():
        raise ValueError("Invalid target or negative usage")
    return frame


if __name__ == "__main__":
    download()
    print(CSV)

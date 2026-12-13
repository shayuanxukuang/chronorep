"""Trace target PC inputs independently back to the archived early-cell matrices."""
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def check():
    records=pd.read_csv(ROOT/"data/records.csv")
    for study,table in records.groupby("study"):
        path=ROOT/"biology/data"/study.lower()/"cells.npz"
        with np.load(path) as z:
            x,names=z["X"],z["family"]
        means={n:x[names==n].mean(axis=0,dtype=np.float64).astype(np.float32)
               for n in set(names)}
        maximum=0
        for job,g in table.groupby("job"):
            y=np.stack([means[n] for n in g.family]).astype(np.float64)
            with np.load(HERE/"gram"/(job+".npz")) as z:
                gram=z["gram"]
                assert np.array_equal(g.row,z["row"])
            rebuilt=y@y.T
            np.testing.assert_allclose(rebuilt,gram,rtol=1e-7,atol=1e-10)
            maximum=max(maximum,float((abs(rebuilt-gram)/gram).max()))
        print(study,"maximum relative discrepancy from early-cell reconstruction",maximum)


if __name__=="__main__":
    check()
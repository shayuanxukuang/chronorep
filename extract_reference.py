"""Export the three reference draws needed by software/replay.py, from the previous analysis."""
from pathlib import Path
import hashlib,json,shutil,sys
import pandas as pd
here=Path(__file__).resolve().parent
root=Path(sys.argv[1])
(here/"data").mkdir(exist_ok=True)
src=json.loads((here/"software/verification.json").read_text())['original']
for name in ["data/records.csv","tables/calibration.csv","tables/predictions.parquet"]:
    original=root/name
    assert hashlib.sha256(original.read_bytes()).hexdigest()==src[name]
    if name.endswith(".csv"):
        shutil.copyfile(original,here/name)
    else:
        table=pd.read_parquet(original,filters=[("method","==","Shrink-half"),("seed","==",2026121300)])
        assert table.groupby("m").size().to_dict()=={8:1462,16:1462,32:1424}
        table.to_parquet(here/name,index=False)
        print("Saved",len(table),"reference predictions")
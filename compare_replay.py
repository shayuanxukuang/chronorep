"""Run from an untouched extraction, giving the path of a second, regenerated copy."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import hashlib
import json
def check(other):
    if not __debug__:raise RuntimeError("Do not run with -O")
    base=Path(__file__).resolve().parent
    other=other.resolve()
    assert not base.samefile(other)
    spec=json.loads((base/'MANIFEST.json').read_text(encoding="utf8"))
    def original(rel):
        p=base/rel
        with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==spec[rel],rel
        return p
    for rel in ('invivo/data/paired.npz','transfer/inputs/sample4.npz'):
        with np.load(original(rel)) as a,np.load(other/rel) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                if a[k].dtype.kind=='f':
                    np.testing.assert_allclose(a[k],b[k],atol=1e-7,rtol=1e-6)
                else:np.testing.assert_array_equal(a[k],b[k])
        print("Matched",rel)
    paths=['invivo/'+name+'.csv' for name in (
        'identity/joint','identity/components','data/families','data/overlap','observations',
        'predictions','fits','summary','exchange','purged','sensitivity','margins')]
    paths+=['transfer/'+name+'.csv' for name in (
        'source_counts','target_counts','scores','contrasts','resamples','schedules','diagnostics')]
    paths+=['transfer/predictions.csv.gz']
    n=0
    for rel in paths:
        a=pd.read_csv(original(rel))
        b=pd.read_csv(other/rel)
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-9,rtol=1e-9,obj=rel)
        n+=len(a)
    print('Matched',len(paths),'tables and',n,'rows. Numeric comparison uses atol=rtol=1e-9.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replayed_copy",type=Path)
    check(parser.parse_args().replayed_copy)
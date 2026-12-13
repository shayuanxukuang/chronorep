"""Optional byte-level check against the separate original analysis cache."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from run import ARMS,HERE,SCORES
from summarize import LEGACY


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(old, new):
    ref=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert digest(old/"DONE.json")==ref["original_draw_manifest_sha256"]
    entries=json.loads((old/"DONE.json").read_text(encoding="utf8"))["sha256"]
    assert len(entries)==330
    total=0
    for name,expected in sorted(entries.items()):
        assert digest(old/name)==expected
        with np.load(old/name) as a, np.load(new/name) as b:
            assert np.array_equal(a["idx"],b["idx"])
            assert tuple(b["metrics"])==SCORES and tuple(b["methods"])==ARMS
            first=a["results"]
            second=b["scores"]
            cols=[list(a["metrics"]).index(s) for s in SCORES]
            for i,k in enumerate(ARMS):
                if k in LEGACY:
                    j=list(a["methods"]).index(LEGACY[k])
                    diff=first[:,j][:,cols]-second[:,i]
                    assert not np.count_nonzero(diff), (name,k,abs(diff).max())
                    total+=diff.size
            source=json.loads(str(a["params"]))
            fresh=json.loads(str(b["params"]))
            assert len(source)==len(fresh)
            for orig,check in zip(source,fresh):
                for key in ("job","study","origin","fold","m","seed","ntest","cal_rows","shrink"):
                    assert orig[key]==check[key]
                assert orig["Offset-RNA"]==check["offset_penalty"]
    return dict(draws=len(entries),methods=list(LEGACY),metrics=list(SCORES),
                scalar_comparisons=total,maximum_absolute_difference=0.0,
                identical_folds_calibration_rows_and_selected_penalties=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("original_draw_cache",type=Path)
    ap.add_argument("--new",type=Path,default=HERE/"tmp"/"draws")
    args=ap.parse_args()
    audit=compare(args.original_draw_cache,args.new)
    print(audit)
    (HERE/"reference_check.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
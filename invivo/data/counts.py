"""Download only the 14 named author-processed expression matrices from GEO."""
from pathlib import Path
import concurrent.futures as cf
import csv
import hashlib
import subprocess

HERE = Path(__file__).resolve().parent
RAW = HERE.parent/"tmp"/"raw"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3940nnn/"
CATALOG = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE134nnn/GSE134242/suppl/filelist.txt"


def fetch_metadata():
    suffixes = ["1_genes", "1_samp_id", "4_genes", "4_samp_id_flat", "4_cell_bcs_flat"]
    out = HERE/"geo_index.csv"
    expected = {r["file"]:r["sha256"] for r in csv.DictReader(out.read_text().splitlines())} if out.exists() else {}
    rows = []
    for suffix in suffixes:
        filename = "GSE134242_ARF2019_Sample"+suffix+".txt.gz"
        target = RAW/filename
        url = CATALOG.replace("filelist.txt",filename)
        if not target.exists():
            subprocess.run(["curl","-fsSL","--retry","3",url,"-o",str(target)],check=True)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if filename in expected:
            assert digest == expected[filename]
        rows.append([filename,url,target.stat().st_size,digest])
    with out.open("w",encoding="utf8",newline="") as handle:
        csv.writer(handle).writerows([["file","url","bytes","sha256"],*rows])


def download(row):
    file = row["Name"]
    size = int(row["Size"])
    target = RAW/file
    src = URL + file.split("_")[0] + "/suppl/" + file
    if not target.exists() or target.stat().st_size != size:
        # GEO range requests avoid restarting long single-stream transfers.
        with target.open("wb") as handle:
            start = 0
            while start < size:
                stop = min(start + 2000000, size) - 1
                block = subprocess.check_output(["curl", "-fsSL", "--max-time", "90",
                     "--connect-timeout", "15", "--retry", "3", "--range", f"{start}-{stop}", src])
                if len(block) == size and start == 0:
                    handle.write(block)
                    break
                assert len(block) == stop-start+1, file
                handle.write(block)
                start = stop+1
    assert target.stat().st_size == size
    if file in expected:
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected[file]
    print(file,size,flush=True)


if __name__=="__main__":
    RAW.mkdir(exist_ok=True,parents=True)
    fetch_metadata()
    expected = {}
    for path in HERE.glob("T?_sources.csv"):
        for r in csv.DictReader(path.read_text().splitlines()):
            expected[r["file"]] = r["sha256"]
    if not (RAW/"filelist.txt").exists():
        subprocess.run(["curl","-fsSL","--retry","3",CATALOG,"-o",str(RAW/"filelist.txt")], check=True)
    files = [row for row in csv.DictReader((RAW/"filelist.txt").read_text().splitlines(),delimiter="\t")
             if any(x in row["Name"] for x in ("_85_", "_E2_", "_E3_"))]
    assert len(files) == 14
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,files))


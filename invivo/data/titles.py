"""Document discrepancies between public record titles and expression filenames."""
from pathlib import Path
import csv,subprocess,concurrent.futures as cf,re
raw=Path(__file__).resolve().parents[1]/"tmp/raw"
def query(file):
    gsm=file.split("_")[0]
    dest=raw/f"{gsm}.txt"
    url=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}&targ=self&form=text&view=full"
    if not dest.exists():
        subprocess.run(["curl","-fsSL","--retry","2","--max-time","45",url,"-o",str(dest)],check=True)
    lines=dest.read_text(encoding="utf8").splitlines()
    title,=[x.split(" = ",1)[1] for x in lines if x.startswith("!Sample_title = ")]
    assert any(x.endswith("/"+file) for x in lines if x.startswith("!Sample_supplementary_file_"))
    print(gsm,title,file,flush=True)
    return [gsm,title,file,url]
if __name__=="__main__":
    files=[row['Name'] for row in csv.DictReader((raw/"filelist.txt").read_text().splitlines(),delimiter='\t')
           if any(x in row['Name'] for x in ("_85_", "_E2_", "_E3_"))]
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(query,files))
    with open(Path(__file__).resolve().parent/"geo_titles.csv","w",newline="",encoding="utf8") as handle:
        writer=csv.writer(handle)
        writer.writerow(["accession","title","supplementary_file","url"])
        writer.writerows(rows)


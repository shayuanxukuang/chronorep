"""Acquire small relevant GEO processed UMI matrices, verifying sizes from GEO archive catalog."""
from pathlib import Path
import csv, subprocess, time, concurrent.futures as cf
root=Path(__file__).resolve().parent/"tmp"
tsv_url="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3940nnn/"
def get(row):
    name=row['Name']
    gsm=name.split('_')[0]
    target=root/name
    if target.exists() and target.stat().st_size==int(row['Size']):
        return
    src=tsv_url+gsm+"/suppl/"+name
    for j in range(4):
        r=subprocess.run(["curl","-fsSL","--max-time","120","--connect-timeout","15",src,"-o",str(target)])
        if r.returncode==0 and target.stat().st_size==int(row["Size"]):
            print(name,target.stat().st_size,flush=True)
            return
        time.sleep(3+j)
    raise IOError(src)
if __name__=="__main__":
    root.mkdir(exist_ok=True,parents=True)
    subprocess.run(["curl","-fsSL","https://ftp.ncbi.nlm.nih.gov/geo/series/GSE134nnn/GSE134242/suppl/filelist.txt","-o",str(root/"filelist.txt")],check=True)
    files=[row for row in csv.DictReader((root/"filelist.txt").read_text().splitlines(),delimiter='\t')
           if any(x in row['Name'] for x in ("_1992_",))]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get,files))


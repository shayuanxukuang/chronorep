"""Check public accession inventories without running any external models."""
from pathlib import Path
import csv,gzip,re,json,collections
p=Path(__file__).resolve().parent
rows=[]
for f in sorted(p.glob('GSM*.txt')):
 urls=[u.replace('ftp://','https://') for u in re.findall(r'ftp://[^\s]+\.gz', f.read_text(encoding='utf8'))]
 paths=[p/u.split('/')[-1] for u in urls]
 features=next(a for a in paths if "features.tsv" in a.name)
 with gzip.open(features,"rt") as h:
  m=[r for r in csv.reader(h,delimiter="\t") if r[2]!="Gene Expression"]
 ids=set(row[0] for row in m)
 call=next((a for a in paths if 'calls_per_cell' in a.name),None)
 n=0
 if call:
  assert len(m)==3 and ids=={'B0301','B0302','B0303'}
  with gzip.open(call,'rt') as h:
   for row in csv.DictReader(h):
    assert set(row['feature_call'].split('|'))<=ids
    n+=1
 else: assert not ids
 rows.append(dict(sample=f.stem,features=features.name,non_gene_features=sorted(ids),call_rows=n,processed_urls=urls))
assert len(rows)==12 and sum(bool(r['call_rows']) for r in rows)==6
with (p/'ena.tsv').open() as f:runs=list(csv.DictReader(f,delimiter='\t'))
total=sum(int(t) for r in runs for t in r['fastq_bytes'].split(';'))
assert len(runs)==18 and total==399378998496
lib=collections.Counter((p/"T1T2_samp_id_flat.txt").read_text().split())
assert {k.split('_')[1] for k in lib if k.startswith("T2_")}=={"E2","E3"}
assert {k.split('_')[2] for k in lib if k.startswith("T1_")}=={"85"}
report=dict(GSE326529=rows,fastq_bytes_skipped=total,GSE134242=lib)
(p/"audit.json").write_text(json.dumps(report,indent=2))
print("Passed 12 sample checks, 18 read runs, and primary/secondary library identities")
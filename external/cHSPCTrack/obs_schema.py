"""Public, anonymous metadata only. No matrix, sequences, barcodes or individual identifiers saved."""
import requests, io, h5py, numpy as np, pandas as pd, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
URL = 'https://chspctrack.s3.amazonaws.com/cHSPCTrack/cells_with_clone_info.h5ad'
SIZE = 2640664779
TAG = '"0f9a4f81270476b686e7a9237e2a7866-158"'
class HeaderReader(io.RawIOBase):
    def __init__(self):
        self.cache={}
        self.i=0
        self.session=requests.Session()
        self.bytes=0
        self.started=time.monotonic()
        self.prefetch=4096
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.i
    def seek(self,offset,whence=0):
        self.i=[0,self.i,SIZE][whence]+offset
        return self.i
    def readinto(self,buf):
        i=self.i;n=len(buf)
        if i>=SIZE: return 0
        n=min(n,SIZE-i)
        for base,b in self.cache.items():
            if base<=i and i+n<=base+len(b):
                buf[:n]=b[i-base:i-base+n]
                self.i+=n
                return n
        length = min(SIZE-i,max(self.prefetch,n))
        if self.bytes+length>7_000_000 or time.monotonic()-self.started>150:
            raise RuntimeError('metadata budget reached')
        with self.session.get(URL,headers={'Range':f'bytes={i}-{i+length-1}','If-Match':TAG},
                              timeout=(6,12),stream=True) as r:
            assert r.status_code==206 and r.headers['Content-Range']==f'bytes {i}-{i+length-1}/{SIZE}'
            assert r.headers['ETag']==TAG
            block=r.raw.read(length)
            assert len(block)==length
        self.cache[i]=block
        self.bytes+=length
        self.i+=n
        buf[:n]=block[:n]
        print('metadata',len(self.cache),self.bytes,int(time.monotonic()-self.started),flush=True)
        return n

def text(v):
    return v.decode() if isinstance(v,bytes) else str(v)

def schema():
    fobj=HeaderReader()
    with h5py.File(fobj,'r') as f:
        obs=f['obs']
        columns=list(map(text,obs.attrs['column-order']))
        print(columns,flush=True)
        (HERE/'OBS_SCHEMA.json').write_text(json.dumps(dict(url=URL,size=SIZE,etag=TAG,columns=columns,
            metadata_bytes=fobj.bytes),indent=2)+'\n',encoding='utf8')
if __name__=='__main__':schema()


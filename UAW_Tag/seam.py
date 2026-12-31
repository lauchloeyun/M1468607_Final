"""第 1.1 節的 RGB 銜接處標籤。圖案座標以原始影像左上角為基準。"""
import numpy as np, hmac,struct
from functools import lru_cache
from UAW import uaw                                 # 沿用 UAW 的圖案大小與讀編號方法

@lru_cache(None)
def carriers(h,w):
    # 從外圈的 RGB 通道等距取 128 個位置
    y,x=np.indices((h,w))
    edge=(y==0)|(x==0)|(y==h-1)|(x==w-1)
    idx=np.flatnonzero(np.repeat(edge.ravel(),3))
    return idx[np.arange(128)*len(idx)//128]

def rects(shape):
    h,w=shape[:2]
    if min(h,w)<30: raise ValueError("影像長寬須至少 30 像素")
    for r in range(h//30):
        for c in range(w//30):
            last_r,last_c=r==h//30-1,c==w//30-1
            yield r*30,c*30,(h if last_r else (r+1)*30),(w if last_c else (c+1)*30),2*last_r+last_c

def seal(block,key,did,r,c,flags,write=False):
    h,w=block.shape[:2]
    a=block.flatten()
    ix=carriers(h,w)
    old=np.packbits(a[ix]&1).tobytes()
    a[ix]&=254
    header=struct.pack('>QIIHHB',did,r,c,h,w,flags)
    tag=hmac.digest(key,b'SEAM-RGB-v1'+header+a.tobytes(),'sha256')[:16]
    if write:
        a[ix]|=np.unpackbits(np.frombuffer(tag,np.uint8))
        block[:]=a.reshape(block.shape)
    return hmac.compare_digest(tag,old)

def embed(base,key,did):
    out=base.copy()
    for y,x,v,u,flag in rects(out.shape):
        seal(out[y:v,x:u],key,did,y//30,x//30,flag,True)
    return out

def check(im,key,did):
    if did is None: return None
    return np.array([not seal(im[y:v,x:u],key,did,y//30,x//30,f)
                     for y,x,v,u,f in rects(im.shape)])

def verdict(bad):
    if bad is None: return 'ID_UNRECOVERABLE'
    if not bad.any():return 'AUTHENTIC'
    return 'LOCALIZED_ANOMALY' if bad.mean()<=.5 else 'WIDESPREAD_FAILURE'

def decode(im,sync=None):
    bits=uaw.extract(im,sync=sync)
    return None if bits is None else uaw.bits_id(bits)

def inspect(im,key):
    '''完整檢查一張圖，回傳（結果, 文件編號, 逐塊結果）。大範圍不相符時，再試著依銜接處重新對齊裁切過的圖。'''
    sync={};did=decode(im,sync);bad=check(im,key,did);v=verdict(bad)
    if v=='WIDESPREAD_FAILURE':
        a=align(im,key,did,sync)
        if a is not None and a[-1].mean()<=.5:return '已裁切',did,a[-1]
    return {'ID_UNRECOVERABLE':'無法讀取編號','AUTHENTIC':'通過','LOCALIZED_ANOMALY':'部分異常','WIDESPREAD_FAILURE':'大範圍失敗'}[v],did,bad

def align(im,key,did,sync):
    """僅在裁切模式使用，以 UAW 對稱軸相位推定原座標，驗證內部完整區塊。
    不傳入裁切起點、原圖或正確編號。每方向最多搜尋約 2400 像素的位移。
    """
    if did is None or sync.get('bw')!=240 or sync.get('bh')!=240:return None
    h,w=im.shape[:2]
    y,x=sync['y']%30,sync['x']%30
    rows,cols=(h-y)//30-1,(w-x)//30-1
    if min(rows,cols)<3:return None
    # 僅使用可由標籤確認的對齊，最下列與最右欄保守排除
    def ok(i,j,r,c):
        a,b=y+i*30,x+j*30
        return seal(im[a:a+30,b:b+30],key,did,r+i,c+j,0)
    for r in range((y-sync['y'])//30%8,81,8):
        for c in range((x-sync['x'])//30%8,81,8):
            if sum(ok(i,j,r,c) for i,j in [(0,0),(rows//2,cols//2),(rows-1,cols-1)])<2:continue
            bad=np.array([[not ok(i,j,r,c) for j in range(cols)] for i in range(rows)])
            return (y,x,rows,cols,r,c,bad)
    return None

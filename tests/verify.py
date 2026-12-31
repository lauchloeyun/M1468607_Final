"""已知輸入的功能測試，僅使用合成文件及標準測試向量。"""
import secrets
import numpy as np
from PIL import Image
import hmac,unittest
from common import dataset
from UAW import uaw
from UAW_Tag import seam

class Functional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g,m=dataset.make('transcript',7060)
        cls.did=int(m['doc_id'],16);cls.key=secrets.token_bytes(32)
        cls.base=uaw.embed(np.repeat(g[...,None],3,2),uaw.id_bits(cls.did))
        cls.tag=seam.embed(cls.base,cls.key,cls.did)
    def test_standard_vector(self):
        """HMAC 標準測試向量"""
        self.assertEqual(hmac.digest(b'Jefe',b'what do ya want for nothing?','sha256').hex(),
                         '5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843')
    def test_border(self):
        """標籤只寫在外圈，每個數值最多改變 1"""
        delta=self.base^self.tag
        self.assertLessEqual(delta.max(),1)
        for y,x,v,u,_ in seam.rects(delta.shape):
            self.assertFalse(delta[y+1:v-1,x+1:u-1].any())
    def test_clean_png(self):
        """PNG 存檔再讀回，標籤仍然相符"""
        import io
        b=io.BytesIO();Image.fromarray(self.tag).save(b,format='PNG');b.seek(0)
        a=np.array(Image.open(b))
        self.assertEqual(seam.decode(a),self.did)
        self.assertFalse(seam.check(a,self.key,self.did).any())
    def test_wrong_key(self):
        """用錯金鑰，每一塊都對不上"""
        self.assertTrue(seam.check(self.tag,secrets.token_bytes(32),self.did).all())
    def test_middle_and_remainder(self):
        """只改一個像素，剛好標出那一塊"""
        a=self.tag.copy();a[15,15,1]^=2;a[-1,-1,2]^=2
        bad=seam.check(a,self.key,seam.decode(a))
        self.assertEqual(np.where(bad)[0].tolist(),[0,len(bad)-1])
    def test_grid(self):
        """區塊剛好蓋滿整張圖"""
        counts=np.zeros(self.tag.shape[:2],np.uint8)
        for y,x,v,u,_ in seam.rects(self.tag.shape): counts[y:v,x:u]+=1
        self.assertTrue((counts==1).all())
    def test_bit_conversion(self):
        """文件編號與 64 個 0、1 互相轉換"""
        self.assertEqual(uaw.bits_id(uaw.id_bits(self.did)),self.did)
    def test_crop_alignment(self):
        """裁切後重新對齊銜接處"""
        a=self.tag[47:,79:].copy();sync={}
        rid=seam.decode(a,sync)
        self.assertEqual(rid,self.did)
        result=seam.align(a,self.key,rid,sync)
        self.assertIsNotNone(result)
        y,x,n,m,r,c,bad=result
        self.assertEqual((y+47,x+79),(30*r,30*c))
        self.assertFalse(bad.any())
class _Print(unittest.TextTestResult):
    def addSuccess(self,t): print('通過　',t.shortDescription())
    def addFailure(self,t,e): super().addFailure(t,e);print('失敗　',t.shortDescription())
    def addError(self,t,e): super().addError(t,e);print('錯誤　',t,e[1])
def run():
    """在 Notebook 裡執行全部測試並印出中文說明。"""
    import io
    r=unittest.TextTestRunner(stream=io.StringIO(),resultclass=_Print).run(unittest.defaultTestLoader.loadTestsFromTestCase(Functional))
    print(f'\n{r.testsRun} 項測試，{r.testsRun-len(r.failures)-len(r.errors)} 項通過')
if __name__=='__main__':unittest.main(verbosity=2)

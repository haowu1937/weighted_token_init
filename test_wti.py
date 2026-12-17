import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from experiment import GR,train,rows
from sid import transfer,mapping,suffix,masks

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.model=GR(4)
        self.random=GR(4)
        self.s={'C':np.tile([[4,0,1,0],[6,2,1,0],[0,0,0,0],[0,0,0,0]],(4,1,1)),
                'new':np.tile(np.arange(4)[:,None],(1,4))}
        self.model.bias.data.normal_()
    def test_mix(self):
        for method in ('weighted','uniform','max','norm','hungarian'):
            m=copy.deepcopy(self.model)
            x=transfer(m,self.random,self.s,method)
            for key in ('E','O','bias'):
                old,p,q=[getattr(a,key).detach() for a in (self.model,m,self.random)]
                for j in range(4):
                    torch.testing.assert_close(p[j,x[3,j]],q[j,3])
                    if method=='hungarian':
                        torch.testing.assert_close(p[j,x[0,j]],old[j,x[0,j]])
                        self.assertEqual(len(set(x[:,j])),4)
                        continue
                    a={'max':0.,'uniform':.5}.get(method,.4)
                    want=a*old[j,0]+(1-a)*old[j,1]
                    if method=='norm' and key!='bias':
                        want=want/want.norm()*(a*old[j,0].norm()+(1-a)*old[j,1].norm())
                    torch.testing.assert_close(p[j,0],want)
                    torch.testing.assert_close(p[j,1],old[j,1])
                    if method=='max':
                        torch.testing.assert_close(p[j,2],old[j,0])
            torch.testing.assert_close(m.encoder.weight,self.model.encoder.weight)
    def test_tied(self):
        m=copy.deepcopy(self.model)
        m.O=m.E
        transfer(m,self.random,self.s,'weighted')
        self.assertIs(m.O,m.E)
        torch.testing.assert_close(m.E[:,0],self.model.E[:,0]*.4+self.model.E[:,1]*.6)
    def test_zero(self):
        self.model.E.data.zero_()
        transfer(self.model,self.random,self.s,'norm')
        self.assertTrue((self.model.E[:,:3]==0).all())
    def test_overflow(self):
        a=np.zeros((200,3),int)
        self.assertTrue(np.array_equal(suffix(a[:150],5),suffix(a,5)[:150]))
        self.assertEqual(len(np.unique(suffix(a,5),axis=0)),200)
    def test_beam(self):
        # Exhaustive ranking when all competitive prefixes fit.
        k=20
        s=np.array([[j%4,j//4,1,j%7] for j in range(20)])
        m=GR(k)
        x=torch.zeros(1,10,4,dtype=torch.long)
        pred=m.beam(x,masks(s,k,'cpu')).numpy()[0]
        y=torch.as_tensor(s)
        logp=m(x.expand(len(y),-1,-1),y).log_softmax(-1)
        exact=logp.gather(2,y[:,:,None]).sum(1).ravel().argsort(descending=True)+1
        self.assertTrue(np.array_equal(exact,pred))
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            data=dict(length=np.ones(80,int),prev=np.arange(80),i=np.tile(np.arange(1,5),20))
            a,b=copy.deepcopy(self.model),copy.deepcopy(self.model)
            def fit(m,name,steps):
                train(m,self.s['new'],data,np.arange(1,80),{},87,Path(d)/name,steps,'cpu','tiny',8)
            fit(a,'a.pt',[2,5])
            fit(b,'b.pt',[2])
            b=GR(4)
            fit(b,'b.pt',[2,5])
            for p,q in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
if __name__=='__main__':
    unittest.main()

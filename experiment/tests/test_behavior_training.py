import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from experiment.src.trainable_sae_subset import JumpSTE,L0STE,TrainableSAESubset,tensor_hash
from experiment.src.behavior_losses import preservation_loss,representation_loss,sequence_event_logprobs

class FakeSAE(torch.nn.Module):
    def __init__(self):
        super().__init__();torch.manual_seed(12)
        for key,value in {'W_enc':torch.randn(5,8)*.1,'W_dec':torch.randn(8,5),'b_enc':torch.ones(8),'b_dec':torch.randn(5),'threshold':torch.ones(8)*.4}.items():self.register_buffer(key,value)
    def encode(self,h):
        a=h@self.W_enc+self.b_enc;return a.relu()*(a>self.threshold)
    def decode(self,z):return z@self.W_dec+self.b_dec

class TrainingTests(unittest.TestCase):
    def test_jump_true_forward_and_surrogate(self):
        x=torch.tensor([[.98,1.02],[.2,1.8]],requires_grad=True);theta=torch.ones(2,requires_grad=True)
        y=JumpSTE.apply(x,theta,.1);self.assertTrue(torch.equal(y,torch.tensor([[0.,1.02],[0.,1.8]])))
        y.sum().backward();torch.testing.assert_close(x.grad,torch.tensor([[0.,1.],[0.,1.]]));torch.testing.assert_close(theta.grad,torch.tensor([-10.,-10.]))
    def test_l0_threshold_ste_only(self):
        x=torch.tensor([[.98,1.02]],requires_grad=True);theta=torch.ones(2,requires_grad=True)
        L0STE.apply(x,theta,.1).sum().backward();torch.testing.assert_close(x.grad,torch.zeros_like(x));torch.testing.assert_close(theta.grad,torch.tensor([-10.,-10.]))
    def test_active_clamp_encoder_decoder_grad(self):
        sub=TrainableSAESubset(FakeSAE(),0,3);h=torch.ones(2,5);d=sub.delta(h,2.)
        torch.testing.assert_close(d,(2.-sub.target_z(h))[:,None]*sub.decoder[0]);d.square().sum().backward()
        self.assertGreater(sub.encoder.grad[0].norm().item(),0);self.assertGreater(sub.decoder.grad[0].norm().item(),0)
        self.assertTrue(torch.equal(sub.delta(h,2.,u=0),torch.zeros_like(h)))
    def test_representation_inactive_grad(self):
        p=torch.tensor(-2.,requires_grad=True);n=torch.tensor(-1.,requires_grad=True);theta=torch.tensor(1.,requires_grad=True)
        representation_loss(p,n,theta,1.,.5).backward();self.assertLess(p.grad,0);self.assertGreater(n.grad,0);self.assertNotEqual(theta.grad,0)
    def test_freeze_project_reload_export(self):
        base=FakeSAE();sub=TrainableSAESubset(base,0,3);before={k:tensor_hash(v) for k,v in base.state_dict().items()}
        opt=torch.optim.AdamW(sub.parameters(),lr=.01,weight_decay=0);h=torch.ones(4,5)
        sub.reconstruct(h).square().mean().backward();opt.step();sub.project()
        self.assertEqual(before,{k:tensor_hash(v) for k,v in base.state_dict().items()});torch.testing.assert_close(sub.decoder.norm(dim=1),sub.decoder_norms)
        other=TrainableSAESubset(base,0,3);other.load_trainable_state(sub.trainable_state());torch.testing.assert_close(other.reconstruct(h),sub.reconstruct(h))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'full.npz';sub.export(p)
            with np.load(p) as a:
                frozen=[i for i in range(8) if i not in sub.indices.tolist()]
                np.testing.assert_array_equal(a['W_dec'][frozen],base.W_dec[frozen]);np.testing.assert_array_equal(a['W_enc'][:,frozen],base.W_enc[:,frozen]);np.testing.assert_array_equal(a['b_dec'],base.b_dec)
    def test_preservation_relative_and_mass(self):
        q=torch.tensor([[1.,2.,3.,4.,-3.]]);logq=q[:,:4].log_softmax(-1);mass=q[:,:4].logsumexp(-1)-q.logsumexp(-1)
        self.assertAlmostEqual(preservation_loss(q,logq,mass,[0,1,2,3]).item(),0,places=6)
        changed=q.clone();changed[:,-1]=8.;changed.requires_grad_(True)
        loss=preservation_loss(changed,logq,mass,[0,1,2,3]);loss.backward();self.assertGreater(loss.item(),0);self.assertGreater(changed.grad[0,-1],0)
    def test_unseen_prompt_and_minimal_no_format(self):
        import yaml
        from experiment.src.behavior_training_data import task_prompt
        from experiment.src.data import MCQSample
        cfg=yaml.safe_load(Path('experiment/configs/sae_train_pilot.yaml').read_text())
        sample=MCQSample('test','Which number is prime?',dict(zip('ABCD',['4','5','6','8'])),'B','test')
        main=task_prompt(sample,cfg);self.assertNotIn('JSON',main);self.assertNotIn('{"answer"',main);self.assertEqual(main.count('问题：'),1)
        seen=task_prompt(sample,cfg,'json',1);unseen=task_prompt(sample,cfg,'repr_unseen',1)
        self.assertNotEqual(seen,unseen);self.assertIn('机器可读',unseen);self.assertNotIn('用 JSON 返回答案',unseen)

    def test_full_option_sequences(self):
        lp=torch.tensor([[-1.,-2.,-99.],[-3.,-4.,-5.]])
        torch.testing.assert_close(sequence_event_logprobs(lp,torch.tensor([2,3])),torch.tensor([-3.,-12.]))
if __name__=='__main__':unittest.main()

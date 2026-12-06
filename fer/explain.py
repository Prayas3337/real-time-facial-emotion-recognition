"""Grad-CAM utilities for convolutional models."""
import torch
import torch.nn.functional as F

class GradCAM:
    def __init__(self, model, target_layer):
        self.model=model; self.activation=None; self.gradient=None
        self.hook=target_layer.register_forward_hook(self._forward)
        self.grad_hook=target_layer.register_full_backward_hook(self._backward)
    def _forward(self,module,args,out): self.activation=out
    def _backward(self,module,grad_input,grad_output): self.gradient=grad_output[0]
    def __call__(self, inputs, class_index=None):
        self.model.zero_grad(set_to_none=True); logits=self.model(inputs)
        if class_index is None: class_index=int(logits.argmax(1)[0])
        logits[:,class_index].sum().backward()
        weights=self.gradient.mean(dim=(2,3),keepdim=True)
        cam=F.relu((weights*self.activation).sum(dim=1,keepdim=True))
        cam=F.interpolate(cam,size=inputs.shape[-2:],mode='bilinear',align_corners=False)
        cam=cam[0,0]; return (cam-cam.min())/(cam.max()-cam.min()+1e-8), logits.detach()
    def close(self): self.hook.remove(); self.grad_hook.remove()

def target_layer_for(model):
    if hasattr(model,'network'): return model.network.features[-1]
    return model.features[3].net[3]


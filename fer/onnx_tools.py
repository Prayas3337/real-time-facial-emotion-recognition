"""ONNX export, CPU inference and benchmark helpers."""
import argparse, time, json
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from .inference import load_checkpoint
from config import ONNX_DIR, CLASS_NAMES

class ONNXEmotionClassifier:
    """ONNX Runtime adapter for already-preprocessed grayscale face batches."""
    def __init__(self, path, providers=None):
        self.session=ort.InferenceSession(str(path),providers=providers or ['CPUExecutionProvider'])
        self.input_name=self.session.get_inputs()[0].name
    def predict_proba(self, batch_nchw):
        x=np.asarray(batch_nchw,dtype=np.float32)
        if x.ndim!=4 or x.shape[1:]!=(1,48,48): raise ValueError('Expected float32 NCHW batch with shape (N, 1, 48, 48)')
        logits=self.session.run(None,{self.input_name:x})[0]
        logits=logits-logits.max(axis=1,keepdims=True); exp=np.exp(logits)
        return exp/exp.sum(axis=1,keepdims=True)

def export(checkpoint, model_name, output, device='cpu'):
    model=load_checkpoint(checkpoint,model_name,device).eval()
    dummy=torch.zeros(1,1,48,48,device=device); output.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(model,dummy,str(output),input_names=['image'],output_names=['logits'],
                      dynamic_axes={'image':{0:'batch'},'logits':{0:'batch'}},opset_version=17)
    return output

def benchmark(checkpoint, model_name, onnx_path, warmup=20, runs=100):
    model=load_checkpoint(checkpoint,model_name,'cpu'); sample=torch.zeros(1,1,48,48)
    session=ort.InferenceSession(str(onnx_path),providers=['CPUExecutionProvider'])
    x=sample.numpy(); input_name=session.get_inputs()[0].name
    for _ in range(warmup): model(sample);session.run(None,{input_name:x})
    def measure(fn):
        start=time.perf_counter()
        for _ in range(runs): fn()
        elapsed=time.perf_counter()-start
        return {'mean_latency_ms':elapsed/runs*1000,'fps':runs/elapsed}
    result={'pytorch_cpu':measure(lambda:model(sample)), 'onnxruntime_cpu':measure(lambda:session.run(None,{input_name:x})),
            'pytorch_size_bytes':Path(checkpoint).stat().st_size,'onnx_size_bytes':onnx_path.stat().st_size,
            'warmup_runs':warmup,'timed_runs':runs,'note':'Single synthetic 48x48 image; excludes face detection and camera capture.'}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--model',choices=['cnn','mobilenet'],required=True)
    p.add_argument('--output',type=Path,default=None);p.add_argument('--runs',type=int,default=100);a=p.parse_args()
    target=a.output or ONNX_DIR/f'{a.model}.onnx';export(a.checkpoint,a.model,target)
    result=benchmark(a.checkpoint,a.model,target,runs=a.runs);target.with_suffix('.benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()


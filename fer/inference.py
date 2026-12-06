"""OpenCV webcam inference with face detection and temporal probability smoothing."""
from collections import deque
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from config import CLASS_NAMES

PREPROCESS = transforms.Compose([transforms.Resize((48,48)), transforms.ToTensor(), transforms.Normalize((.5,),(.5,))])

def load_checkpoint(path, model_name=None, device='cpu'):
    from .models import build_model
    ckpt=torch.load(path,map_location=device,weights_only=False); name=model_name or ckpt['model']
    model=build_model(name,pretrained=False).to(device); model.load_state_dict(ckpt['state_dict']); model.eval()
    return model

class EmotionCamera:
    def __init__(self, model, device='cpu', smooth_window=10):
        self.model=model.eval(); self.device=device
        self.detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        if self.detector.empty(): raise RuntimeError('OpenCV Haar face detector could not be loaded')
        self.fallback_detectors=[]
        if self.device=='cpu':
            # Small 48×48 CNN inference is faster without oversized OpenMP pools.
            torch.set_num_threads(1)
        self.history=deque(maxlen=smooth_window); self.last_frame_time=time.perf_counter(); self.fps=0.
        self.latest_label=None; self.latest_confidence=0.0
    @torch.inference_mode()
    def process(self, frame):
        self.latest_label=None
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        # Webcam lighting varies much more than the FER training images. Use a
        # contrast-normalized copy for detection, while keeping the original
        # grayscale pixels for classification so model preprocessing is stable.
        height,width=gray.shape
        scale=min(1.0,480.0/max(width,height))
        if scale<1.0:
            small_gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        else:
            small_gray=gray
        detection=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(small_gray)
        options=dict(scaleFactor=1.08,minNeighbors=6,minSize=(30,30),flags=cv2.CASCADE_SCALE_IMAGE)
        faces=self.detector.detectMultiScale(detection,**options)
        # Some webcams have already well-balanced lighting; retrying the raw
        # frame covers those cases without paying the extra pass every frame.
        if len(faces)==0:
            faces=self.detector.detectMultiScale(small_gray,**options)
        # Haar cascades can mistake patterned clothing or furniture for faces.
        # Keep plausible, roughly square detections in the upper camera area,
        # then classify only the largest face to keep CPU webcam rates usable.
        if scale<1.0:
            faces=[tuple(int(round(v/scale)) for v in face) for face in faces]
        h_frame,w_frame=gray.shape
        faces=[(x,y,w,h) for x,y,w,h in faces
               if .72 <= (w/max(h,1)) <= 1.35 and y+h*.5 < h_frame*.72]
        faces=sorted(faces,key=lambda face:face[2]*face[3],reverse=True)[:1]
        for x,y,w,h in faces:
            crop=Image.fromarray(gray[y:y+h,x:x+w])
            x_tensor=PREPROCESS(crop).unsqueeze(0).to(self.device)
            probs=torch.softmax(self.model(x_tensor),dim=1)[0].cpu().numpy()
            self.history.append(probs)
            smoothed=np.mean(self.history,axis=0); cls=int(smoothed.argmax()); confidence=float(smoothed[cls])
            self.latest_label=CLASS_NAMES[cls]; self.latest_confidence=confidence
            cv2.rectangle(frame,(x,y),(x+w,y+h),(60,220,80),2)
            cv2.putText(frame,f'{CLASS_NAMES[cls]} {confidence:.1%}',(x,max(y-10,20)),cv2.FONT_HERSHEY_SIMPLEX,.65,(60,220,80),2)
        now=time.perf_counter(); delta=now-self.last_frame_time; self.last_frame_time=now
        if delta>0: self.fps=.9*self.fps+.1/delta if self.fps else 1/delta
        cv2.putText(frame,f'FPS {self.fps:.1f}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        return frame

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--device',default='cpu');a=p.parse_args()
    camera=cv2.VideoCapture(0)
    if not camera.isOpened(): raise RuntimeError('Unable to open webcam')
    app=EmotionCamera(load_checkpoint(a.checkpoint,device=a.device),a.device)
    try:
        while True:
            ok,frame=camera.read()
            if not ok: break
            cv2.imshow('FER-2013 Emotion Recognition — press Q to quit',app.process(frame))
            if cv2.waitKey(1)&0xFF==ord('q'): break
    finally: camera.release();cv2.destroyAllWindows()
if __name__=='__main__':main()


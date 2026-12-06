"""Streamlit FER dashboard. Launch with: streamlit run app.py"""
import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import torch
from PIL import Image
from config import CLASS_NAMES, CHECKPOINTS_DIR, REPORTS_DIR
from fer.inference import EmotionCamera, load_checkpoint, PREPROCESS
from fer.explain import GradCAM, target_layer_for

st.set_page_config(page_title='FER-2013 Emotion Recognition',page_icon='🙂',layout='wide')
st.title('Real-Time Facial Emotion Recognition')
st.caption('FER-2013 research demo. Facial expressions do not reliably reveal a person’s internal emotional state.')
device='cuda' if torch.cuda.is_available() else 'cpu'
names=['cnn','mobilenet']; available=[n for n in names if (CHECKPOINTS_DIR/f'{n}.pt').exists()]
page=st.sidebar.radio('View',['Live webcam','Evaluation','Explainability'])
if page=='Live webcam':
    if not available: st.info('Train a checkpoint first. See README.md for commands.')
    else:
        model_name=st.sidebar.selectbox('Model',available); model=load_checkpoint(CHECKPOINTS_DIR/f'{model_name}.pt',device=device)
        class Transformer(VideoProcessorBase):
            def __init__(self):
                self.pipeline=EmotionCamera(model,device);self.counts={name:0 for name in CLASS_NAMES};self.timeline=[];self.last_sample=0
            def transform(self,frame):
                image=frame.to_ndarray(format='bgr24');annotated=self.pipeline.process(image)
                if self.pipeline.latest_label:
                    self.counts[self.pipeline.latest_label]+=1
                    now=pd.Timestamp.now()
                    if now.timestamp()-self.last_sample>=1:
                        self.timeline.append((now,self.pipeline.latest_label));self.last_sample=now.timestamp()
                        self.timeline=self.timeline[-3600:]
                return annotated
        ctx=webrtc_streamer(key='fer-camera',video_processor_factory=Transformer,
            rtc_configuration=RTCConfiguration({'iceServers':[{'urls':['stun:stun.l.google.com:19302']}]}),
            media_stream_constraints={'video':True,'audio':False},async_processing=True)
        if ctx.video_processor:
            transformer=ctx.video_processor
            st.metric('FPS',f'{transformer.pipeline.fps:.1f}')
            st.subheader('Emotion distribution');st.bar_chart(pd.Series(transformer.counts))
            if transformer.timeline:
                timeline=pd.DataFrame(transformer.timeline,columns=['time','emotion']).set_index('time')
                st.subheader('Emotion timeline');st.dataframe(timeline.tail(50),use_container_width=True)
elif page=='Evaluation':
    rows=[]
    for name in names:
        metrics=REPORTS_DIR/f'{name}_test_metrics.json'
        if metrics.exists():
            record=json.loads(metrics.read_text()); rows.append({'Model':name,**{k:record.get(k) for k in ('accuracy','precision_macro','recall_macro','f1_macro')}})
    if rows: st.subheader('Held-out test metrics');st.dataframe(pd.DataFrame(rows).set_index('Model'),use_container_width=True)
    else: st.info('No measured test reports found. Run the evaluation script after training.')
    for name in names:
        curve=REPORTS_DIR/f'{name}_history.json';cm=REPORTS_DIR/f'{name}_confusion_matrix.png'
        if curve.exists():
            history=json.loads(curve.read_text()); st.subheader(f'{name} training history')
            st.line_chart(pd.DataFrame({k:v for k,v in history.items() if 'loss' in k}))
        if cm.exists(): st.image(str(cm),caption=f'{name} test confusion matrix')
elif page=='Explainability':
    if not available: st.info('Train a checkpoint first.')
    else:
        model_name=st.selectbox('Model',available); uploaded=st.file_uploader('Upload a face image',type=['png','jpg','jpeg'])
        if uploaded:
            model=load_checkpoint(CHECKPOINTS_DIR/f'{model_name}.pt',device=device)
            image=Image.open(uploaded).convert('L'); tensor=PREPROCESS(image).unsqueeze(0).to(device)
            cam_engine=GradCAM(model,target_layer_for(model))
            cam,logits=cam_engine(tensor);cam_engine.close()
            probability=torch.softmax(logits,1)[0];label=int(probability.argmax())
            col1,col2=st.columns(2);col1.image(image,caption=f'Prediction: {CLASS_NAMES[label]} ({probability[label]:.1%})')
            cmap=plt.get_cmap('jet')(cam.cpu().numpy())[...,:3]; base=np.asarray(image.resize((48,48))).astype(float)/255
            overlay=np.clip(.55*base[...,None]+.45*cmap,0,1);col2.image(overlay,caption='Grad-CAM heatmap overlay')


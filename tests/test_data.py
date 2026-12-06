import numpy as np
import pandas as pd
import pytest
from fer.data import load_fer_csv, split_indices, class_weights, dataset_splits

def test_csv_validation_and_splits(tmp_path):
    frame=pd.DataFrame({'emotion':np.repeat(np.arange(7),10),
                        'pixels':[' '.join(['0']*2304)]*70})
    path=tmp_path/'fer.csv';frame.to_csv(path,index=False)
    loaded=load_fer_csv(path);train,val,test=split_indices(loaded.emotion)
    assert len(set(train)&set(val))==0 and len(set(train)&set(test))==0 and len(set(val)&set(test))==0
    assert len(train)+len(val)+len(test)==len(loaded)
    assert class_weights(loaded.emotion,train).shape==(7,)

def test_csv_rejects_invalid_pixel_count(tmp_path):
    path=tmp_path/'bad.csv';pd.DataFrame({'emotion':[0],'pixels':['0 1']}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='2304'):
        load_fer_csv(path)

def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError): split_indices([0,1],.8,.3)

def test_official_usage_splits_are_preserved():
    frame=pd.DataFrame({'emotion':list(range(7))*3,
                        'pixels':[' '.join(['0']*2304)]*21,
                        'Usage':['Training']*7+['PublicTest']*7+['PrivateTest']*7})
    train,val,test=dataset_splits(frame)
    assert set(frame.iloc[train].Usage)=={'Training'}
    assert set(frame.iloc[val].Usage)=={'PublicTest'}
    assert set(frame.iloc[test].Usage)=={'PrivateTest'}


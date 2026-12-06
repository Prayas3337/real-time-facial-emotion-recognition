"""Validate FER-2013 CSV and create reproducible split/distribution artifacts."""
import argparse, json
from pathlib import Path
from .data import load_fer_csv, dataset_splits, write_distribution
from config import REPORTS_DIR, SEED

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--csv',required=True,type=Path)
    parser.add_argument('--seed',type=int,default=SEED);args=parser.parse_args()
    frame=load_fer_csv(args.csv);train,val,test=dataset_splits(frame,seed=args.seed)
    REPORTS_DIR.mkdir(parents=True,exist_ok=True)
    manifest={'seed':args.seed,'train':train.tolist(),'validation':val.tolist(),'test':test.tolist()}
    (REPORTS_DIR/'split.json').write_text(json.dumps(manifest,indent=2))
    for name,indices in [('train',train),('validation',val),('test',test)]:
        counts=write_distribution(frame,indices,REPORTS_DIR/f'{name}_class_distribution.csv')
        print(f'{name}: {len(indices)} rows; {counts.set_index("class_name")["count"].to_dict()}')
    print(f'Validated {len(frame)} FER rows; split manifest at {REPORTS_DIR / "split.json"}')
if __name__=='__main__':main()


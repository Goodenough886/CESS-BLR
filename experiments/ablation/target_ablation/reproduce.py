"""python -B -X utf8 reproduce.py (tables only), or pass --raw NEW_DIR for full local verification."""
from pathlib import Path
import sys,os,tempfile,shutil,hashlib,argparse,subprocess
P=Path(__file__).resolve().parent
ORIGINAL=P/'out'
def check_files():
    f=P/'SHA256SUMS.txt'
    if f.exists():
        text_suffixes={'.py','.md','.csv','.json','.txt'}
        for line in f.read_text(encoding='utf8').splitlines():
            h,k=line.split('  ',1)
            data=(P/k).read_bytes()
            if Path(k).suffix.lower() in text_suffixes:
                data=data.replace(b'\r\n',b'\n')
            assert hashlib.sha256(data).hexdigest()==h,k
        print('Archive hashes verified')
def run(folder,raw):
    env=dict(os.environ,PYTHONUNBUFFERED='1',ABL_OUT=str(folder.resolve()),N_JOBS=str(args.workers),
        CESS_EXT_CACHE=str(args.cache.resolve()),BLINK_DATA=str(args.video.resolve()),
        JSEN_1A=str((args.bank or args.cache.resolve().parents[1]/'1A.mat').resolve()))
    if raw:
        for key in ('CESS_EXT_CACHE','BLINK_DATA','JSEN_1A'):
            if not Path(env[key]).exists():raise FileNotFoundError(env[key])
        folder.mkdir(exist_ok=False,parents=True)
        tasks=['run_inject','real','probe','diagnostics','scale_check','analyze']
    else:
        for name in ['injections','trains','video','erp','probe','detector','scale_diag','scale_video']:
            shutil.copyfile(ORIGINAL/(name+'.csv'),folder/(name+'.csv'))
        tasks=['analyze']
    for stage in tasks:
        print('Recomputing',stage,flush=True)
        subprocess.run([sys.executable,'-X','utf8','-B',stage+'.py'],cwd=P,env=env,check=True)
    import pandas as pd
    ref=sorted(ORIGINAL.glob('*.csv'))
    assert len(ref)==24 and len(list(folder.glob('*.csv')))==len(ref)
    for a in ref:
        b=folder/a.name
        first,second=[pd.read_csv(z,float_precision='round_trip') for z in [a,b]]
        pd.testing.assert_frame_equal(first,second,check_dtype=False,atol=1e-8,rtol=1e-9)
    print('Verified',len(ref),'CSV files. Raw signal rerun',raw)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,help='New folder for complete recomputation')
    p.add_argument('--workers',type=int,default=6)
    home=Path.home()
    p.add_argument('--cache',type=Path,default=home/'Documents'/'eeg_cache')
    p.add_argument('--bank',type=Path)
    p.add_argument('--video',type=Path,default=home/'Documents'/'EEG-EyeBlinks')
    args=p.parse_args()
    check_files()
    if args.raw:run(args.raw.resolve(),True)
    else:
        with tempfile.TemporaryDirectory() as folder:run(Path(folder),False)

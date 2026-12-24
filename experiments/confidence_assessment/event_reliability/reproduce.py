"""Verify tables or rerun raw signal processing. Never overwrite the supplied results."""
from pathlib import Path
import argparse,subprocess,os,sys,shutil,time
B=Path(__file__).resolve().parent
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,help='A NEW destination directory for full replay')
    p.add_argument('--cache',type=Path,default=os.environ.get('CESS_EXT_CACHE'))
    p.add_argument('--bank',type=Path,default=os.environ.get('JSEN_1A'))
    p.add_argument('--video',type=Path,default=os.environ.get('BLINK_DATA'))
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    import tempfile
    env=os.environ.copy()
    for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',N_JOBS=str(a.workers))
    def call(name):
        subprocess.run([sys.executable,'-B','-X','utf8',str(B/(name+'.py'))],cwd=B,env=env,check=True)
    call('test_control')
    t=time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        out=(a.raw or Path(tmp)).resolve()
        if a.raw:
            if not a.cache or not a.video:raise ValueError('Set --cache and --video or the corresponding environment variables')
            bank=a.bank or a.cache.resolve().parents[1]/'1A.mat'
            assert bank.is_file() and a.video.is_dir() and (a.cache/'ERP').is_dir() and (a.cache/'MMIDB').is_dir()
            out.mkdir(exist_ok=False,parents=True)
            env.update(BLINK_DATA=str(a.video.resolve()),CESS_EXT_CACHE=str(a.cache.resolve()),JSEN_1A=str(bank.resolve()))
        env['ABL_OUT']=str(out)
        if a.raw:
            for task in ['develop','run_inject','real','transfer','probe']:call(task)
        else:
            for name in ['development','injections','audit_inject','trains','video','audit_video','erp','transfer','probe']:
                shutil.copyfile(B/'out'/(name+'.csv'),out/(name+'.csv'))
        for task in ['analysis','calibration','compare_no_p2']:call(task)
        import pandas as pd
        checked=0
        for f in sorted((B/'out').glob('*.csv')):
            if f.name=='baseline_check.csv':continue
            other=out/f.name
            assert other.is_file(),other
            if other.read_bytes()!=f.read_bytes():
                def read(q):return pd.read_csv(q,float_precision='round_trip')
                x=read(f);y=read(other)
                for table in (x,y):
                    for col in ['signature','output_sha']:
                        if col in table:del table[col]
                pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,atol=1e-7,rtol=1e-7)
                print('Numeric match only. Check precision and platform:',f.name)
            checked+=1
        print('Successfully compared',checked,'tables. Elapsed seconds',round(time.perf_counter()-t,1))
if __name__=='__main__':run()

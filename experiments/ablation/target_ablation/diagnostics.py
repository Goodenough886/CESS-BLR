"""Exploratory trace of the fixed detector. No updating, retuning or reference fed to it."""
from design import *
from concurrent.futures import ProcessPoolExecutor
from run_inject import write
def trace(ix):
    rows=[]
    for tag,s,x,ps in design(ix):
        y,d=strict_local_clean(x,FS)
        p=d['detection']
        e=[q for q in d['events'] if abs(q['peak']-3000)<=20] if ps else []
        assert len(e)<=1
        rows.append(dict(**tag,output_sha=sha(y),sd_ratio=p['sigma_bg']/tag['sigma'],
           previous_mask_rms=rms((y-x)[abs(np.arange(N)-3000)>120])/tag['sigma'] if len(ps)<2 else None,
           final_sd_ratio=d['sigma_bg_lf']/tag['sigma'],amp_ratio=p['amplitude_threshold']/tag['sigma'],
           pass1=p['pass1'],pass2=p['pass2'],center_first=int(e[0]['source']=='pass1') if e else 0,
           center_second=int(e[0]['source']=='pass2') if e else 0))
    return rows
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('N_JOBS','6'))) as ex:
        write('detector',[z for group in ex.map(trace,range(65)) for z in group])
if __name__=='__main__':run()

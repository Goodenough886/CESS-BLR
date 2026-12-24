"""Compare numerical results with the earlier supplement, if present."""
from analyze import *
def check(prev=HERE.parent/'Jsen'/'out'):
    def hist(f):return pd.read_csv(prev/(f+'.csv'),float_precision='round_trip')
    audit=[]
    def test(source,df,pairs,num):
        assert len(df)==num,(source,len(df))
        for a,b in pairs:
            assert np.allclose(df[a],df[b],rtol=1e-9,atol=1.e-8,equal_nan=True),(source,a,b)
            audit.append(dict(dataset=source,n=len(df),field=a,reference=b,
              max_delta=float(np.nanmax(np.abs(df[a]-df[b])))))
    q=rd('injections').query("method=='A0' and count in [0,1]")
    z=hist('matched_scale').query("method=='Final'").rename(columns={'source':'src'})
    a=q.merge(z,on=['bg','donor','src','ratio','signature'],validate='1:1')
    test('injection',a,[('rrmse_x','rrmse_y'),('hit_x','hit_y'),('changed_x','changed_y')],520)
    test('one_event_off',a.query('ratio>0'),[('off_sigma','off_change_sigma')],390)
    # Historical off-window scoring excluded the center even in controls. Compare like masks.
    z0=a[['signature','off_change_sigma']].merge(rd('detector')[['signature','previous_mask_rms']],on='signature',validate='1:1')
    test('historical_mask',z0,[('previous_mask_rms','off_change_sigma')],520)
    p=rd('probe').query("method=='A0' and count==1").merge(hist('transfer').query("method=='Final' and ratio>0"),on=['bg','donor','ratio','signature'],validate='1:1')
    test('probe',p,[('gain_x','gain_y'),('probe_err','probe_error'),('paired_err','paired_error')],195)
    v=rd('video').query("method=='A0'").merge(hist('video').query("method=='Final' and tolerance==100"),on=['cohort','session','subject'],validate='1:1')
    test('video',v,[(c+'_x',c+'_y') for c in ['tp','unmatched','tiles','labels','soft_tp','off_changed','off_energy']],46)
    t=rd('erp').query("method=='A0'").merge(hist('erp').query("method=='Final' and eligible==1"),on=['unit','channel'],validate='1:1')
    test('erp',t,[('target','high_target_rmse'),('low_change','low_trial_change'),('p3_abs','high_p3_abs')],44)
    print('Baseline checks passed, 520 inputs, 195 probes, 46 video records, 44 ERP subject/channels')
    pd.DataFrame(audit).to_csv(HERE/'baseline_check.csv',index=False)
if __name__=='__main__':check()

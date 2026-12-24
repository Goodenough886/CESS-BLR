"""Adaptive zero-crossing reach for offline single-channel CESS-BLR.
The original detection and rescue templates stay fixed. Input labels or reference signals are never used.
"""
import numpy as np
from functools import lru_cache
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from cess_blr.detect import (Candidate, lowpass, background, location_scale, surrogate_thresholds,
                            _bounds, _merge, _local_transient, matched_ncc)
from cess_blr.optimized import optimized_config
from cess_blr.strict_local import apply_profile, strict_local_profile
from .core_fixed import evaluate_given
from cess_blr.refine import intervals

@lru_cache(32)
def _quiet_cfg(cfg):
    return cfg.with_updates(snap_crossings=False)

def _reach(side, cfg):
    """Interpolate the first half-height crossing outward from the peak. Units are samples."""
    lower=2*cfg.quiet_s*cfg.fs
    upper=.5*cfg.min_peak_distance_s*cfg.fs
    r=abs(side[:int(np.ceil(upper/2))+2])
    if not len(r) or r[0]==0:return upper
    half=.5*r[0]
    ix=np.flatnonzero(r[1:]<=half)
    if not len(ix):return upper
    j=int(ix[0])
    width=j+(r[j]-half)/(r[j]-r[j+1])
    return float(min(upper,max(lower,2*width)))

def _allowed(side,extension,cfg):
    """Full reach to L, cubic decay up to 2L. The original edge taper remains active."""
    if extension<=2*cfg.quiet_s*cfg.fs:return extension
    L=_reach(side,cfg)
    if extension<=L:return extension
    if extension>=2*L:return 0
    u=(extension-L)/L
    return int(round(extension*(1-u*u*(3-2*u))))

def geometry(y,crossings,peak,sigma,cfg):
    """Return quiet, original and revised half-open intervals for the same peak."""
    a,b=_bounds(y,crossings,peak,sigma,_quiet_cfg(cfg))
    if not cfg.snap_crossings:return (a,b),(a,b),(a,b)
    left=max(0,peak-round(cfg.max_left_s*cfg.fs))
    right=min(len(y),peak+1+round(cfg.max_right_s*cfg.fs))
    before=crossings[(crossings>=left)&(crossings<=a)]
    after=crossings[(crossings>=b)&(crossings<right)]
    i=int(before[-1]) if before.size else a
    j=int(after[0])+1 if after.size else b
    if (b-a)/cfg.fs<cfg.min_duration_s:
        return (a,b),(i,j),(i,j)
    u=a-_allowed(y[peak::-1],a-i,cfg)
    v=b+_allowed(y[peak:],j-b,cfg)
    assert i<=u<=a<=peak<b<=v<=j
    return (a,b),(i,j),(u,v)

def _post_detection(candidates,recovered,y,cs,sigma,cfg,details):
    """Freeze both detection passes before making any changes to correction supports."""
    fs=cfg.fs
    distance=max(1,round(fs*cfg.min_peak_distance_s))
    hold=max(1,round(cfg.quiet_s*fs))
    lookup={}
    def remember(e,quiet,old,goal,fit,repaired):
        lookup[e.peak]=goal
        if details is not None and old!=goal:
            assert old==_bounds(y,cs,e.peak,sigma,cfg)
            details.append(dict(peak=int(e.peak),rescue=int(e.source=='pass2'),quiet_start=quiet[0],quiet_end=quiet[1],
                      old_start=old[0],old_end=old[1],new_start=goal[0],new_end=goal[1],
                      fit_start=fit[0],fit_end=fit[1],old_ok=int(not repaired),new_ok=1))
    fitting=[]
    for e in candidates:
        p=e.peak
        quiet,old,goal=geometry(y,cs,p,sigma,cfg)
        if old!=(e.start,e.end) or old==goal:
            fitting.append(e)
            continue
        # Only let a very distant snap change the regression context if a
        # crossing was already seen inside the last quiet interval.
        a,b=quiet;i,j=old;u,v=goal
        if a-i>=distance and np.any((cs>=a)&(cs<a+hold)):i=u
        if j-b>=distance and np.any((cs>=b-hold)&(cs<b)):j=v
        assert e.start<=i<=u<=a<=p<b<=v<=j<=e.end
        t=Candidate(i,j,p,e.source,e.peak_z,e.envelope_z)
        fitting.append(t)
        remember(e,quiet,old,goal,(i,j),False)
    guards=list(candidates)
    for ev,quiet,old in sorted(recovered,key=lambda r:-r[0].peak_z):
        if any(abs(ev.peak-e.peak)<distance or (ev.start<e.end and ev.end>e.start) for e in guards):
            continue
        if cfg.transient_gate and len(candidates)<cfg.template_min_events:
            cutoff=cfg.isolated_envelope_z
            if cfg.isolated_length_adjust:cutoff=max(cutoff,float(np.sqrt(2*np.log(len(y)))))
            if ev.envelope_z<cutoff or not _local_transient(ev,y,sigma,cfg):continue
        guards.append(ev)
        fitting.append(ev)
        remember(ev,quiet,old,(ev.start,ev.end),(ev.start,ev.end),True)
    return sorted(fitting,key=lambda e:e.start),lookup

def _write_taper(raw,out,d,goal,cfg):
    if not goal or not d['events']:return
    hold=max(1,round(cfg.quiet_s*cfg.fs))
    weights=.5+.5*np.cos(np.pi*np.arange(1,hold)/hold)
    allowed=np.zeros(len(raw),bool)
    for e in d['events']:
        i,j=e['start'],e['end']
        a,b=goal.get(e['peak'],(i,j))
        u,v=i,j
        if i<a:
            u=max(i,a-hold)
            sl=slice(u+1,a)
            out[i:u+1]=raw[i:u+1]
            if a-u>1:
                out[sl]=raw[sl]+(out[sl]-raw[sl])*weights[:a-u-1][::-1]
        if j>b:
            v=min(j,b+hold)
            sl=slice(b,v-1)
            out[v-1:j]=raw[v-1:j]
            if v-b>1:
                out[sl]=raw[sl]+(out[sl]-raw[sl])*weights[:v-b-1]
        assert i<=u<=a<=e['peak']<b<=v<=j
        e.update(fit_start=i,fit_end=j,goal_start=a,goal_end=b,start=u,end=v)
        allowed[u+1:v-1]=True
    assert not d['refinement']['brief']['bounds'] and not d['refinement']['slow']['bounds']
    assert np.isfinite(out).all() and np.array_equal(raw[~allowed],out[~allowed])
    d['write_intervals']=intervals(allowed)

def clean(x,fs=200.,*,enabled=True,audit=False):
    """Clean one finite channel, returning the signal and diagnostics. No label is used."""
    raw=np.asarray(x)
    if raw.ndim!=1 or len(raw)<16 or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError('Expected one finite real 1-D channel of length >=16')
    cfg=optimized_config(fs)
    z=raw.astype(float,copy=False)
    details=[] if audit else None
    if np.ptp(z)==0:
        candidates,info,goal=[],{},{}
    else:
        candidates,info,goal=_detect(z,cfg,enabled,details)
    first=evaluate_given(raw,cfg,candidates,info)
    out,d=apply_profile(raw,float(fs),first,strict_local_profile())
    _write_taper(raw,out,d,goal,cfg)
    if audit:d['edge_adjustments']=details
    return out,d

# Original seed and rescue paths, with a side list for overlong primary detections.

def _detect(x, cfg, enabled, details):
    lp = lowpass(x, cfg.fs, cfg.lowpass_hz)
    floor = max(float(np.max(abs(lp))) * 1e-12, np.finfo(float).tiny ** 0.5)
    center, sigma = background(lp, cfg, floor)
    y = lp - center
    win = max(3, round(cfg.energy_window_s * cfg.fs))
    distance = max(1, round(cfg.fs * cfg.min_peak_distance_s))
    refine = max(1, round(cfg.fs * 0.12))
    energy = uniform_filter1d(y * y, size=win, mode="nearest")
    crossings = np.flatnonzero(y[1:] * y[:-1] <= 0) + 1
    e_med, e_sig = location_scale(energy, floor ** 2)
    n_eff = max(2, int(np.ceil(len(energy) / win)))
    univ_e = e_med + e_sig * np.sqrt(2 * np.log(n_eff))
    univ_a = sigma * np.sqrt(2 * np.log(max(len(x), 2)))
    energy_thr, amp_thr = univ_e, univ_a
    sur_e = sur_a = None
    if cfg.surrogate_calibration:
        sur_e, sur_a = surrogate_thresholds(y, sigma, win, cfg)
        energy_thr, amp_thr = max(univ_e, sur_e), max(univ_a, sur_a)
    peaks = find_peaks(energy, height=energy_thr, prominence=e_sig, distance=distance)[0]
    rejected = 0
    recovered = []

    def candidate(p, rescue=False):
        nonlocal rejected
        lo = max(0, int(p) - refine)
        peak = lo + int(np.argmax(abs(y[lo:int(p) + refine + 1])))
        z = float(abs(y[peak]) / sigma)
        if abs(y[peak]) < (cfg.second_pass_amp_z * sigma if rescue else amp_thr):
            return None
        a, b = _bounds(y, crossings, peak, sigma, cfg)
        if enabled and not rescue and (b-a)/cfg.fs>cfg.max_duration_s:
            quiet,old,(u,v)=geometry(y,crossings,peak,sigma,cfg)
            envelope=float(np.sqrt(max(0,energy[peak]))/sigma)
            qualifies=(not cfg.transient_gate or (z>=cfg.min_peak_z and envelope>=cfg.min_envelope_z))
            if qualifies and cfg.min_duration_s<=(v-u)/cfg.fs<=cfg.max_duration_s:
                recovered.append((Candidate(u,v,peak,'pass1',z,envelope),quiet,old))
        if not cfg.min_duration_s <= (b - a) / cfg.fs <= cfg.max_duration_s:
            return None
        envelope = float(np.sqrt(max(0, energy[peak])) / sigma)
        if cfg.transient_gate and ((not rescue and z < cfg.min_peak_z) or
                                   envelope < cfg.min_envelope_z):
            rejected += 1
            return None
        return Candidate(a, b, peak, "pass2" if rescue else "pass1", z, envelope)

    seeds = _merge([e for p in peaks if (e := candidate(p))], y)
    added = []
    if cfg.second_pass and len(seeds) >= cfg.second_pass_min_seeds:
        score = matched_ncc(y, seeds, cfg)
        for p in find_peaks(score, height=cfg.second_pass_ncc, distance=distance)[0]:
            if any(abs(p - e.peak) < distance or e.start <= p < e.end for e in seeds):
                continue
            event = candidate(p, True)
            if event and all(abs(event.peak - e.peak) >= distance for e in seeds):
                added.append(event)
    events = _merge(seeds + added, y)
    if cfg.transient_gate and len(events) < cfg.template_min_events:
        cutoff = cfg.isolated_envelope_z
        if cfg.isolated_length_adjust:
            cutoff = max(cutoff, float(np.sqrt(2 * np.log(len(x)))))
        kept = [e for e in events if e.envelope_z >= cutoff
                and _local_transient(e, y, sigma, cfg)]
        rejected += len(events) - len(kept)
        events = kept
    goal={}
    if enabled:
        events,goal=_post_detection(events,recovered,y,crossings,sigma,cfg,details)
    return events, dict(
        center=center,
        sigma_bg=sigma,
        centered=y,
        energy_threshold=float(energy_thr),
        amplitude_threshold=float(amp_thr),
        universal_energy_threshold=float(univ_e),
        universal_amplitude_threshold=float(univ_a),
        surrogate_energy_threshold=sur_e,
        surrogate_amplitude_threshold=sur_a,
        pass1=len(seeds),
        pass2=len(added),
        transient_rejections=rejected,
    ),goal

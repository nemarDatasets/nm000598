"""dep1023e (review hand-off wave; Bruno 22 Oct 13:36 CEST "push everything to nemar private ASAP", 23 Oct 18:23 "private, and
yes preprocessed", 18:42 "epoch data can count! if there is timeseries, count!!!"): preprocessed / epoched human iEEG releases ->
PRIVATE, never-published BIDS-iEEG DERIVATIVE trees.

Modes (one per release; see each function's docstring):
  seg : Zenodo 8058006 (Seger, Lega, Ekstrom 2023, hippocampal theta, navigation / mental simulation; trial-level int16 250 Hz)
  sti : figshare 1579238 (Stillova 2015, ANT / PMC / hippocampus ERP; EEGLAB epochs)
  rog : figshare 7633418 (Rogers 2019, human micro-ECoG 2 s windows; S1, S2 only, mouse M1/M2 excluded)
Every run is read back (raw bytes and MNE) and compared with the release values; the release files are kept in sourcedata/
(MAT files: only the text-header creation day set to 01, data bytes identical).
Usage: python dep1023e_conv.py <mode> <out_tree>     Prints CONVERT_DONE when every run reads back exactly.
"""
import glob, hashlib, json, os, re, shutil, sys, zipfile

import numpy as np
import scipy.io as sio

R = "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005"
W = f"{R}/work/dep1023e"
sys.path.insert(0, f"{R}/harness")
from b3w3_common import wjson, wtsv, write_vhdr, scrub_mat_header, add_electrodes_na  # noqa: E402
import mne  # noqa: E402

mne.set_log_level("ERROR")
MODE, OUT = sys.argv[1], sys.argv[2]
COLS = ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency", "reference", "group", "status", "status_description", "description"]
QD = []


def copy_scrubbed_mat(src, dst):
    b = open(src, "rb").read()
    nb, _ = scrub_mat_header(b)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(nb)
    return len(nb) == len(b) and nb[116:] == b[116:]


def write_run(D, stem, X, fs, names, comment, units=None):
    """X: samples x channels. int16 -> INT_16 (exact); float -> IEEE_FLOAT_32. Returns (roundtrip_exact, n_not_exact, mne_ok)."""
    if X.dtype == np.int16:
        Xw, fmt = np.ascontiguousarray(X.astype("<i2")), "INT_16"
        n_inexact = 0
    else:
        X = X.astype(np.float64)
        Xw, fmt = np.ascontiguousarray(X.astype("<f4")), "IEEE_FLOAT_32"
        n_inexact = int(np.sum(Xw.astype(np.float64) != X)) - int(np.sum(np.isnan(X)))
    Xw.tofile(os.path.join(D, stem + ".eeg"))
    write_vhdr(os.path.join(D, stem), X.shape[1], fs, names, units or ["n/a"] * X.shape[1], fmt=fmt, comment=comment)
    back = np.fromfile(os.path.join(D, stem + ".eeg"), dtype=Xw.dtype).reshape(X.shape)
    rt = bool(np.array_equal(back, Xw, equal_nan=True)) and (fmt == "IEEE_FLOAT_32" or bool(np.array_equal(back, X)))
    raw = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=True)
    g = raw.get_data().T
    ref = Xw.astype(np.float64)
    mne_ok = raw.n_times == X.shape[0] and len(raw.ch_names) == X.shape[1] and any(
        np.allclose(g, ref * k, rtol=1e-6, atol=0, equal_nan=True) for k in (1.0, 1e-6))
    if fmt == "IEEE_FLOAT_32":
        fin = np.isfinite(X)
        QD.append(dict(stem=stem, max_rel_err_f32=float(np.max(np.abs(ref[fin] - X[fin]) / np.maximum(np.abs(X[fin]), 1e-300))) if fin.any() else 0.0))
    else:
        QD.append(dict(stem=stem, max_rel_err_f32=0.0, int16_exact=True))
    return rt, n_inexact, bool(mne_ok)


def priv_text(rec, lic_sentence):
    return (f"Private NEMAR copy of {rec}; do not publish. {lic_sentence} This copy was deposited as a PRIVATE, never-published "
            "NEMAR dataset by decision of Bruno Aristimunha (October 2026: \"push everything to nemar private\"; then: preprocessed "
            "and epoched time series count). Publication, release or any change of visibility is not authorised for this copy.")


def s_(x):
    """MATLAB cell/char -> python str."""
    while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        x = x.flat[0]
    if isinstance(x, np.ndarray):
        if x.dtype.kind in "US":
            return "".join(x.ravel().tolist()) if x.size else ""
        if x.size == 1:
            v = x.flat[0]
            return str(int(v)) if float(v).is_integer() else repr(float(v))
        if x.size == 0:
            return "n/a"
        return " ".join(str(v) for v in x.ravel().tolist())
    return str(x)


# ================================================================================================ seg
SEGX = f"{W}/seg-8058006/extracted/Seger_et_al_2023_iEEG_data/files"
SEGFS = 250.0


def seg_session(s, env, sub, sh, E, conds, task_desc, recs):
    es = sorted([e for e in E if e["subject"] == s and e["env"] == env], key=lambda e: e["elec"])
    envs = [env]
    ses = f"ses-{env}"
    D = os.path.join(OUT, sub, ses, "ieeg"); os.makedirs(D, exist_ok=True)
    names = [f"E{e['elec']}" for e in es]
    assert len(set(names)) == len(names), (s, env, names)
    for task, blk, fld, tf, per_trial_t in conds:
        arrs = []
        for e in es:
            b = getattr(e["data"], blk, None)
            if b is None or not hasattr(b, fld):
                arrs.append(None); continue
            c = getattr(b, fld)
            c = list(c) if isinstance(c, np.ndarray) and c.dtype == object else [c]
            arrs.append([np.asarray(x).ravel() for x in c])
        if all(a is None for a in arrs):
            continue
        assert all(a is not None for a in arrs), (s, task)
        lens = [tuple(len(x) for x in a) for a in arrs]
        assert len(set(lens)) == 1, (s, task, "trial lengths differ across electrodes")
        ntr = len(arrs[0])
        # int16 in most files; some files hold float64 trials (other storage class). A run is written INT_16 when every value
        # of every trial is an integer in int16 range (exact), otherwise IEEE_FLOAT_32 (n_values_not_exact reported).
        dts = sorted({str(x.dtype) for a in arrs for x in a})
        allint = all((x.dtype.kind in "iu" or bool(np.all(np.isfinite(x)) and np.all(x == np.round(x)))) and x.size and x.min() >= -32768 and x.max() <= 32767
                     for a in arrs for x in a if x.size)
        nconv = 0
        for a in arrs:
            for j, x in enumerate(a):
                if allint and x.dtype != np.int16:
                    a[j] = x.astype(np.int16); nconv += 1
                    assert np.array_equal(a[j].astype(np.float64), x.astype(np.float64))
                elif not allint:
                    a[j] = x.astype(np.float64)
        # identical tVect / trial_info across electrodes
        b0 = getattr(es[0]["data"], blk)
        tv0 = getattr(b0, tf)
        tvs = list(tv0) if per_trial_t else [tv0] * ntr
        tvs = [np.asarray(t).ravel() for t in tvs]
        for e in es[1:]:
            bb = getattr(e["data"], blk)
            t2 = getattr(bb, tf)
            t2 = list(t2) if per_trial_t else [t2] * ntr
            assert all(np.array_equal(np.asarray(a).ravel(), b_) for a, b_ in zip(t2, tvs)), (s, task, "tVect differ")
        ti = getattr(b0, "trial_info", None)
        ti = (list(ti) if isinstance(ti, np.ndarray) else [ti]) if ti is not None else [None] * ntr
        if ti[0] is not None:
            assert len(ti) == ntr, (s, task, len(ti), ntr)
            for e in es[1:]:
                t2 = getattr(getattr(e["data"], blk), "trial_info")
                t2 = list(t2) if isinstance(t2, np.ndarray) else [t2]
                assert [tuple(s_(getattr(x, f)) for f in x._fieldnames) for x in t2] == [tuple(s_(getattr(x, f)) for f in x._fieldnames) for x in ti], (s, task, "trial_info differ")
        X = np.concatenate([np.stack([a[i] for a in arrs], axis=1) for i in range(ntr)], axis=0)
        stem = f"{sub}_{ses}_task-{task}_ieeg"
        rt, ninex, mok = write_run(D, stem, X, SEGFS, names,
                                   f"dep1023e_conv.py: Zenodo 8058006 subject {s} {blk}.{fld}: {ntr} trials concatenated (release order)")
        ev, p0 = [], 0
        fields = list(ti[0]._fieldnames) if ti[0] is not None else []
        for i in range(ntr):
            n = len(arrs[0][i]); tv = tvs[i]
            z = np.where(tv == 0)[0]
            base = [i + 1] + [s_(getattr(ti[i], f)) if ti[i] is not None else "n/a" for f in fields]
            ev.append([round(p0 / SEGFS, 6), round(n / SEGFS, 6), "trial"] + base + [int(tv[0]), int(tv[-1]), n, p0])
            if len(z):
                ev.append([round((p0 + int(z[0])) / SEGFS, 6), 0, "trial_time_zero"] + base + [int(tv[0]), int(tv[-1]), n, p0 + int(z[0])])
            p0 += n
        hdr = ["onset", "duration", "trial_type", "trial_index"] + [f"release_{f}" for f in fields] + ["release_tVect_first_ms", "release_tVect_last_ms", "n_samples", "sample"]
        wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"), hdr, ev)
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS,
             [[nm, "SEEG", "n/a", "n/a", "n/a", SEGFS, "n/a (not stated in the record)", "n/a", "good", "n/a",
               f"release elec_ID {e['elec']}; anat_loc '{e['loc']}'; hemisphere {e['hemi']}; source file {e['file']}"] for nm, e in zip(names, es)])
        dur = X.shape[0] / SEGFS
        buf = 2 * 2.0 * ntr
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": task, "TaskDescription": task_desc[task] + " Trials are concatenated; each trial carries the release 2 s buffer at both ends.",
            "SamplingFrequency": SEGFS, "PowerLineFrequency": 60, "SoftwareFilters": {"AuthorsPreprocessing": {"Description": "initial preprocessing steps as described in Seger et al. 2023, then downsampled to 250 Hz (record text)"}},
            "iEEGReference": "n/a (not stated in the record)", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "depth electrodes; hippocampal contacts only (release anat_loc)",
            "SEEGChannelCount": len(names), "ECOGChannelCount": 0,
            "RecordingType": "epoched", "RecordingDuration": round(dur, 6)})
        recs.append(dict(subject=s, session=ses, task=task, stem=stem, n_trials=ntr, n_channels=len(names), n_samples=int(X.shape[0]),
                         dur_s=dur, buffer_s=buf, release_dtypes=dts, written_as=('int16' if allint else 'float32'), n_trials_cast_exact_to_int16=nconv, roundtrip=rt, mne_ok=mok, n_values_not_exact=ninex, env=envs))
        sh["secs"] += dur; sh["secs_nobuf"] += max(0.0, dur - buf)
        print(stem, ntr, X.shape, "rt", rt, "mne", mok, flush=True)


def seg():
    """Per electrode file: electrode.info (subject_ID, elec_ID, anat_loc, hemi, env_version) and electrode.data with trial-level
    int16 iEEG at 250 Hz, each trial with a 2 s (500 sample) buffer at both ends: nav_and_sim_trials (nav_eeg, sim_eeg + tVect, ms),
    nav_practice_trials (nav_eeg), storefront_pres_trials / crosshair_pres_trials (eeg, one shared tVect).
    One run per (subject, condition) with all electrodes of the subject as channels (trial lengths must agree across electrodes),
    trials concatenated in release order; events = one row per trial (+ trial_info fields) and the t = 0 sample of each trial."""
    files = sorted(glob.glob(f"{SEGX}/electrode_*.mat"), key=lambda p: int(re.search(r"_(\d+)\.mat$", p).group(1)))
    E = []
    for p in files:
        d = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["electrode"]
        inf = d.info
        E.append(dict(file=os.path.basename(p), subject=int(inf.subject_ID), elec=int(inf.elec_ID), loc=str(inf.anat_loc),
                      hemi=str(inf.hemi), env=str(inf.env_version), data=d.data))
    print("electrodes", len(E), flush=True)
    subs = sorted({e["subject"] for e in E})
    recs, part, hrs_all, hrs_nobuf = [], [], 0.0, 0.0
    conds = [("navigation", "nav_and_sim_trials", "nav_eeg", "nav_eeg_tVect", True),
             ("simulation", "nav_and_sim_trials", "sim_eeg", "sim_eeg_tVect", True),
             ("practice", "nav_practice_trials", "nav_eeg", "nav_eeg_tVect", True),
             ("storefront", "storefront_pres_trials", "eeg", "eeg_tVect", False),
             ("crosshair", "crosshair_pres_trials", "eeg", "eeg_tVect", False)]
    task_desc = {
        "navigation": "Navigation trials of the navigation-and-mental-simulation block (release nav_and_sim_trials.nav_eeg): the participant navigates a route between two stores in a virtual town.",
        "simulation": "Mental simulation trials of the same block (release nav_and_sim_trials.sim_eeg): the participant mentally simulates the route just navigated.",
        "practice": "Practice navigation trials (release nav_practice_trials.nav_eeg).",
        "storefront": "Storefront presentation trials (release storefront_pres_trials.eeg).",
        "crosshair": "Crosshair presentation trials (release crosshair_pres_trials.eeg)."}
    sess_all = []
    for s in subs:
        envs_s = sorted({e["env"] for e in E if e["subject"] == s})
        sub = f"sub-{s:02d}"
        sh = {"secs": 0.0, "secs_nobuf": 0.0}
        for env in envs_s:
            sess_all.append((s, env))
            seg_session(s, env, sub, sh, E, conds, task_desc, recs)
        es_all = [e for e in E if e["subject"] == s]
        part.append([sub, s, ",".join(envs_s), len(es_all), ";".join(sorted({e["loc"] for e in es_all})), round(sh["secs"], 3), round(sh["secs_nobuf"], 3)])
        hrs_all += sh["secs"] / 3600; hrs_nobuf += sh["secs_nobuf"] / 3600
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a); names are E<release elec_ID>.",
                      spatial_ref="none: the release has no electrode coordinates")
    SD = os.path.join(OUT, "sourcedata", "zenodo-8058006"); os.makedirs(SD, exist_ok=True); src_ok = True
    for p in files:
        src_ok &= copy_scrubbed_mat(p, os.path.join(SD, os.path.basename(p)))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_subject_ID", "env_version", "n_electrodes", "anat_loc", "signal_s", "signal_s_without_buffers"], part)
    wjson(os.path.join(OUT, "participants.json"), {
        "release_subject_ID": {"Description": "electrode.info.subject_ID in the release"},
        "env_version": {"Description": "electrode.info.env_version (paradigm version)"},
        "n_electrodes": {"Description": "number of released (hippocampal) electrode contacts"},
        "anat_loc": {"Description": "release anatomical labels of the contacts"},
        "signal_s": {"Description": "summed duration of all released trials of this participant (including the 2 s buffers)", "Units": "s"},
        "signal_s_without_buffers": {"Description": "same without the 2 s buffers at both ends of every trial", "Units": "s"}})
    lic = "The record is openly released under CC-BY-4.0 (\"Creative Commons Attribution 4.0 International\")."
    priv = priv_text("Zenodo record 10.5281/zenodo.8058006", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Hippocampal theta during navigation and mental simulation (Seger, Lega, Ekstrom 2023; Zenodo 8058006) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0",
        "Authors": ["Sarah Seger", "Brad C Lega", "Arne D Ekstrom"],
        "HowToAcknowledge": "Cite the Zenodo record doi:10.5281/zenodo.8058006 (Seger S, Lega BC, Ekstrom AD, 2023) and the paper Seger SE, Kriegel JLS, Lega BC, Ekstrom AD, 'Memory-related processing is the primary driver of human hippocampal theta oscillations', Neuron 2023, doi:10.1016/j.neuron.2023.06.015.",
        "ReferencesAndLinks": ["https://doi.org/10.5281/zenodo.8058006", "https://doi.org/10.1016/j.neuron.2023.06.015"],
        "SourceDatasets": [{"DOI": "doi:10.5281/zenodo.8058006", "URL": "https://zenodo.org/records/8058006"}],
        "GeneratedBy": [{"Name": "Authors' preprocessing (Seger et al. 2023)", "Description": "Initial preprocessing as described in the paper, downsampled to 250 Hz, cut into trials with 2 s buffers, int16, hippocampal contacts only (record text)."},
                        {"Name": "dep1023e_conv.py", "Description": "Trials concatenated per (participant, condition), all contacts of a participant as channels, BrainVision INT_16 (values unchanged); release files in sourcedata/. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# Hippocampal theta during navigation and mental simulation (Seger, Lega & Ekstrom 2023) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

## THESE ARE PREPROCESSED TRIALS, NOT CONTINUOUS RECORDINGS
The release holds trial-level iEEG of hippocampal contacts only, after the authors' initial preprocessing and downsampling to
250 Hz. Every trial includes a 2 s (500 sample) buffer at both ends (record text: "all trial level iEEG data contains a 2
second (500 sample) buffer flanking both ends"). Each run here is one condition of one participant: its trials concatenated in
release order, so the run is discontinuous at every trial boundary (`RecordingType` = epoched). Do not analyse a run as a
continuous signal.

## Source and licence
- Zenodo: Sarah Seger, Brad C Lega, Arne D Ekstrom, "Memory related processing is the primary driver of human hippocampal theta
  oscillations" (2023), doi:10.5281/zenodo.8058006. Licence stated by the record: "Creative Commons Attribution 4.0 International"
  (CC-BY-4.0).
- Paper: Seger SE, Kriegel JLS, Lega BC, Ekstrom AD, "Memory-related processing is the primary driver of human hippocampal
  theta oscillations", Neuron (2023), doi:10.1016/j.neuron.2023.06.015.

## Contents
- {len(subs)} participants (`sub-<NN>` = release `subject_ID`), {len(E)} hippocampal contacts in total, {len(recs)} runs.
- Sessions: `ses-env1` / `ses-env2` = release `env_version` (paradigm version: two versions of the virtual town); a participant
  whose contacts appear under both versions has two sessions ({sum(1 for _ in sess_all)} sessions in total). Within a session
  all contacts share the same trials (checked: trial lengths, time vectors and trial_info identical across contacts).
- Tasks: `navigation` and `simulation` (navigation-and-mental-simulation block: navigate a route between two stores of a
  virtual town, then mentally simulate it), `practice` (practice navigation), `storefront` and `crosshair` (presentation trials).
- Signal: {hrs_all:.4f} h of trial signal in total, counted once per session (all channels share the time base), of which
  {hrs_nobuf:.4f} h without the 2 s buffers.
- Values: runs whose release trials are all integers (int16 class, or another class holding only int16-range integers) are
  written as BrainVision INT_16 with exactly the release values; runs with non-integer release values (float64 trials in some
  files) are written as float32 (code/conversion_report.json gives the release classes per run and the number of values that
  are not exactly float32-representable; the exact release values stay in sourcedata/). Every run is read back and compared. Units, the
  reference and the preprocessing filters are not stated in the record (`n/a`); see the paper. `PowerLineFrequency` 60 (US site).
- `events.tsv`: per trial a `trial` row (whole trial incl. buffers) and a `trial_time_zero` row at the sample where the release
  time vector `*_tVect` (ms) is 0, with the release `trial_info` fields (start_store, end_store, speed, trial, catch) where given.
- Channels: `E<elec_ID>`; channels.tsv `description` gives the release anatomical label and hemisphere. No coordinates are in the
  release (electrodes.tsv x, y, z = n/a).
- `sourcedata/zenodo-8058006/`: all {len(files)} release electrode files (MAT text-header creation day set to 01; data bytes
  identical), including the navigation positions (`nav_position`) that are not written as iEEG.

## Relation to other NEMAR datasets
- nm000592 (Seger et al. 2025, ripples and order memory, Zenodo 16414852) holds continuous free-recall sessions of a different
  study (participants `subj_229`..`subj_320`). This release numbers its participants 1-{len(subs)} without a cross-reference,
  so whether some people took part in both studies cannot be determined from the files; the recordings (task, sessions) differ.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, [f"sub-{s:02d}" for s in subs], hrs_all, src_ok, dict(hours_without_buffers=hrs_nobuf, n_electrodes=len(E))


# ================================================================================================ sti
STIS = f"{W}/sti-1579238/src"


def trig_events(t, fs):
    """Trigger channel -> events: maximal runs of samples that differ from the most common (baseline) value."""
    vals, cnt = np.unique(t, return_counts=True)
    base = vals[np.argmax(cnt)]
    on = t != base
    d = np.diff(on.astype(np.int8), prepend=0, append=0)
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    ev = []
    for a, b in zip(st, en):
        seg_ = t[a:b]
        v = seg_[np.argmax(np.abs(seg_ - base))]
        ev.append([round(a / fs, 6), round((b - a) / fs, 6), "trigger", repr(float(v)), int(a), int(b - a)])
    return ev, float(base)


def sti():
    """figshare 1579238 (Stillova et al. 2015 PLoS One): 24 EEGLAB-style MAT files (EEG.data channels x samples float32, EEG.srate,
    EEG.label), one continuous recording per patient and task block (visual / verbal(auditory) x encoding / recognition '-rec').
    Patients 1-3: bilateral ANT DBS leads (L0-L3 left, P0-P3 or R0-R3 right; 'P' = Czech 'pravy' = right), patients 4-6: SEEG
    contacts; last/first channel 'EVT' / 'Foto' = stimulus trigger. RAW tree (continuous); values written as float32 = release values exactly."""
    files = sorted(glob.glob(f"{STIS}/*.mat"))
    recs, subs, secs_tot = [], {}, 0.0
    for p in files:
        fn = os.path.basename(p)
        m = re.match(r"^Pat\.\s*(\d)\s+(.+)\.mat$", fn); assert m, fn
        pt, rest = int(m.group(1)), m.group(2)
        mod = "visual" if "visual" in rest else ("verbal" if "audio" in rest else None); assert mod, fn
        phase = "rec" if re.search(r"[-_]rec$", rest) else "enc"
        task = f"{mod}{phase}"
        E = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["EEG"]
        X = np.asarray(E.data); assert X.dtype == np.float32 and X.ndim == 2, (fn, X.dtype)
        fs = float(E.srate)
        lab = [str(l).strip() for l in np.atleast_1d(E.label)]
        assert len(lab) == X.shape[0]
        sub = f"sub-{pt:02d}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        stem = f"{sub}_task-{task}_ieeg"
        assert not os.path.exists(os.path.join(D, stem + ".eeg")), stem
        names = [l.replace("´", "'") for l in lab]
        tr = [i for i, l in enumerate(lab) if l.upper() in ("EVT", "FOTO")]
        assert len(tr) == 1, (fn, lab)
        types = []
        for i, l in enumerate(lab):
            if i in tr: types.append("TRIG")
            elif pt <= 3: types.append("DBS")
            else: types.append("SEEG")
        rt, ninex, mok = write_run(D, stem, X.T.astype(np.float64), fs, names,
                                   f"dep1023e_conv.py: figshare 1579238 '{fn}' (continuous, values as released)")
        # float32 source -> float32 file: exact
        rt = rt and ninex == 0
        ev, base = trig_events(X[tr[0]].astype(np.float64), fs)
        wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"), ["onset", "duration", "trial_type", "value", "sample", "n_samples"], ev)
        rows = []
        for nm, l, ty in zip(names, lab, types):
            if ty == "TRIG":
                desc = f"stimulus trigger channel as released ('{l}'); baseline value {base!r}; events.tsv lists every run of non-baseline samples"
                grp = "n/a"
            elif ty == "DBS":
                side = "left" if nm.startswith("L") else "right"
                desc = f"ANT DBS lead contact, {side} (release label '{l}')"; grp = nm[0]
            else:
                desc = f"depth (SEEG) contact (release label '{l}'; prime = left hemisphere in the Talairach naming convention)"
                grp = re.match(r"^([A-Za-z]+'?)", nm).group(1) if re.match(r"^[A-Za-z]", nm) else "n/a"
            rows.append([nm, ty, "n/a", "n/a", "n/a", fs, "n/a (not stated in the release)", grp, "good", "n/a", desc])
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS, rows)
        dur = X.shape[1] / fs
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": task,
            "TaskDescription": {"visualenc": "Visual memory task, encoding phase (pictures).", "visualrec": "Visual memory task, recognition phase.",
                                "verbalenc": "Verbal (auditory) memory task, encoding phase (spoken words).", "verbalrec": "Verbal (auditory) memory task, recognition phase."}[task]
                               + " Stillova et al. 2015.",
            "SamplingFrequency": fs, "PowerLineFrequency": 50, "SoftwareFilters": "n/a",
            "iEEGReference": "n/a (not stated in the release)", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "anterior nuclei of the thalamus DBS leads (bilateral)" if pt <= 3 else "depth electrodes (posterior medial cortex / hippocampus, see the paper)",
            "SEEGChannelCount": types.count("SEEG"), "ECOGChannelCount": 0, "TriggerChannelCount": 1,
            "RecordingType": "continuous", "RecordingDuration": round(dur, 6)})
        recs.append(dict(file=fn, subject=pt, task=task, stem=stem, n_channels=len(names), sfreq=fs, n_samples=int(X.shape[1]), dur_s=dur,
                         n_trigger_events=len(ev), roundtrip=rt, mne_ok=mok, n_values_not_exact=ninex))
        subs.setdefault(sub, [pt, 0.0, set()]); subs[sub][1] += dur; subs[sub][2].add(fs)
        secs_tot += dur
        print(stem, X.shape, fs, "rt", rt, "mne", mok, "events", len(ev), flush=True)
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a).",
                      group_fn=lambda n: (re.match(r"^([A-Za-z]+'?)", n).group(1) if re.match(r"^[A-Za-z]", n) else "n/a"),
                      spatial_ref="none: the release has no electrode coordinates")
    SD = os.path.join(OUT, "sourcedata", "figshare-1579238"); os.makedirs(SD, exist_ok=True); src_ok = True
    for p in sorted(glob.glob(f"{STIS}/*")):
        if ".bad-" in p: continue
        q = os.path.join(SD, os.path.basename(p).replace(" ", "_"))
        if p.endswith(".mat"): src_ok &= copy_scrubbed_mat(p, q)
        else: shutil.copyfile(p, q)
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_patient", "implant", "recording_s", "sampling_frequency_hz"],
         [[k, f"Pat.{v[0]}", "ANT DBS leads" if v[0] <= 3 else "SEEG depth electrodes", round(v[1], 3), ";".join(f"{x:.6g}" for x in sorted(v[2]))] for k, v in sorted(subs.items())])
    wjson(os.path.join(OUT, "participants.json"), {
        "release_patient": {"Description": "patient prefix of the release file names"},
        "implant": {"Description": "electrode type, from the channel labels and the paper"},
        "recording_s": {"Description": "summed duration of this patient's released recordings", "Units": "s"},
        "sampling_frequency_hz": {"Description": "EEG.srate of the release files", "Units": "Hz"}})
    hrs = secs_tot / 3600
    lic = "The record is openly released under CC-BY-4.0 (figshare licence field: \"CC BY 4.0\")."
    priv = priv_text("figshare record 10.6084/m9.figshare.1579238.v1", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Anterior thalamic nuclei, posterior medial cortex and hippocampus during visual and verbal memory (Stillova et al. 2015; figshare 1579238) - private NEMAR copy",
        "BIDSVersion": "1.10.0", "DatasetType": "raw", "License": "CC-BY-4.0",
        "Authors": ["Klára Štillová", "Pavel Jurák", "Jan Chládek", "Jan Chrastina", "Josef Halámek", "Martina Bočková", "Silvie Goldemundová", "Ivo Říha", "Ivan Rektor"],
        "HowToAcknowledge": "Cite the figshare record doi:10.6084/m9.figshare.1579238.v1 (Štillová K, 2015) and Štillová K et al., 'The Role of Anterior Nuclei of the Thalamus: A Subcortical Gate in Memory Processing: An Intracerebral Recording Study', PLoS One 2015, doi:10.1371/journal.pone.0140778.",
        "ReferencesAndLinks": ["https://doi.org/10.6084/m9.figshare.1579238.v1", "https://doi.org/10.1371/journal.pone.0140778"],
        "SourceDatasets": [{"DOI": "doi:10.6084/m9.figshare.1579238.v1", "URL": "https://figshare.com/articles/dataset/1579238"}],
        "GeneratedBy": [{"Name": "dep1023e_conv.py", "Description": "EEGLAB-style MAT (EEG.data/srate/label) -> BrainVision float32 (values unchanged); trigger runs -> events.tsv; release files in sourcedata/. Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# ANT, posterior medial cortex and hippocampus during visual and verbal memory (Stillova et al. 2015) - PRIVATE NEMAR COPY

{priv}

## Source and licence
- figshare: Klára Štillová, "The Role of Anterior Nuclei of the Thalamus: a Subcortical Gate in Memory Processing. An
  Intracerebral Recording Study" (2015), doi:10.6084/m9.figshare.1579238.v1. Licence field of the record: "CC BY 4.0".
- Paper: Štillová K, Jurák P, Chládek J, Chrastina J, Halámek J, Bočková M, Goldemundová S, Říha I, Rektor I, PLoS One 2015,
  doi:10.1371/journal.pone.0140778 (St. Anne's University Hospital / CEITEC, Brno).

## Contents
- {len(subs)} patients (`sub-0N` = release `Pat.N`), {len(recs)} continuous recordings, {hrs:.4f} h in total. One recording per
  patient and task block: `visualenc` / `visualrec` (visual memory, encoding / recognition) and `verbalenc` / `verbalrec`
  (verbal memory with auditory words, encoding / recognition). The release names recognition blocks with `-rec`.
- Patients 1-3: bilateral DBS leads in the anterior nuclei of the thalamus (channel type DBS; `L0`-`L3` left, `P0`-`P3`
  or `R0`-`R3` right; `P` = Czech "pravý", right). Patients 4-6: depth (SEEG) contacts as labelled in the release (`B'2`,
  `C3`, ...; the release writes the prime as ´, here as '). Each recording has one stimulus trigger channel as released
  (`EVT` or `Foto`, type TRIG).
- Sampling rates as in the release (EEG.srate: 1000 Hz or 5000 Hz for patients 1-3, written with the release's exact
  floating-point values, and 1024 Hz for patients 4-6).
- Values: exactly the release float32 values (BrainVision IEEE_FLOAT_32, every recording read back and compared). Units,
  reference and any filtering are not stated in the release (`n/a`); see the paper. `PowerLineFrequency` 50 (Czech site).
- `events.tsv`: one `trigger` row per run of trigger-channel samples that differ from the channel's most common value (onset,
  duration, the most deviant value of the run). The meaning of the trigger values (stimulus types) is not documented in the
  release; see the paper for the task design.
- No electrode coordinates, demographic data or behavioural responses are in the release (electrodes.tsv x, y, z = n/a).
- `sourcedata/figshare-1579238/`: all release files (24 MAT recordings + 2 figure images; spaces in names replaced by `_`;
  MAT text-header creation day set to 01, data bytes identical).
- The figshare record describes event-related potentials; the files themselves hold the continuous task recordings
  (not averages), which is why this copy is a raw dataset.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, sorted(subs), hrs, src_ok, dict(n_files=len(files))


# ================================================================================================ rog
ROGS = f"{W}/rog-7633418/src"


def rog():
    """figshare 7633418 v4 (Rogers et al. 2019 PLoS Comput Biol): human micro-ECoG (S1, S2 only; mouse M1/M2 not downloaded, not
    included). Struct S<n>: info (Intan channel metadata, 1 x nch), fs 20000, fsds 4000, grid (channel map), gridspacing (mm), refs,
    epoch = cell 1 x N of (nch x 8001) float64 = 2.0 s windows of downsampled unfiltered LFP (info.txt). One run per subject:
    epochs concatenated in release order; channel order = rows of every epoch = info order."""
    recs, subs, secs = [], [], 0.0
    for sn in ("S1", "S2"):
        d = sio.loadmat(f"{ROGS}/{sn}_data.mat", squeeze_me=True, struct_as_record=False)[sn]
        info = np.atleast_1d(d.info)
        names = [str(x.custom_channel_name) for x in info]
        native = [str(x.native_channel_name) for x in info]
        fs = float(d.fsds)
        eps = [np.asarray(e, dtype=np.float64) for e in np.atleast_1d(d.epoch)]
        nch = len(names)
        assert all(e.shape == (nch, eps[0].shape[1]) for e in eps), (sn, {e.shape for e in eps})
        X = np.concatenate([e.T for e in eps], axis=0)
        sub = f"sub-{sn}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        stem = f"{sub}_task-unstructured_ieeg"
        bvn = [n.replace("-", "") for n in names]
        assert len(set(bvn)) == nch
        rt, ninex, mok = write_run(D, stem, X, fs, bvn, f"dep1023e_conv.py: figshare 7633418 {sn}_data.mat: {len(eps)} 2 s epochs concatenated (release order)")
        L = eps[0].shape[1]
        ev = [[round(i * L / fs, 6), round(L / fs, 6), "epoch", i + 1, i * L] for i in range(len(eps))]
        wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"), ["onset", "duration", "trial_type", "epoch_index", "sample"], ev)
        refs = [int(x) for x in np.atleast_1d(d.refs)]
        imp = [getattr(x, "electrode_impedance_magnitude", None) for x in info]
        rows = []
        for i, (n, nn, x) in enumerate(zip(bvn, native, info)):
            im = np.atleast_1d(x.electrode_impedance_magnitude)
            rows.append([n, "ECOG", "n/a", "n/a", "n/a", fs, "n/a (release field refs: " + ",".join(map(str, refs)) + ")", "grid", "good", "n/a",
                         f"Intan native channel {nn}, port {x.port_name}; release impedance magnitude {im.flat[0] if im.size else 'n/a'} (0 = not measured)"])
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS, rows)
        dur = X.shape[0] / fs
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": "unstructured", "TaskDescription": "Unlabelled 2.0 s windows; info.txt: experimental tasks and/or changes in anaesthesia occurred during the recordings, but the windows are released without labels.",
            "SamplingFrequency": fs, "PowerLineFrequency": 60, "SoftwareFilters": {"Downsampling": {"Description": "20 kHz -> 4 kHz by the authors; otherwise unfiltered LFP (info.txt)"}},
            "iEEGReference": "n/a (release field refs lists channel numbers " + ",".join(map(str, refs)) + ")", "iEEGGround": "n/a",
            "iEEGPlacementScheme": f"submillimetre micro-ECoG grid on or near the superior temporal gyrus, {float(d.gridspacing)} mm contact spacing (info.txt)",
            "ECOGChannelCount": nch, "SEEGChannelCount": 0, "RecordingType": "epoched", "EpochLength": round(L / fs, 6), "RecordingDuration": round(dur, 6)})
        recs.append(dict(subject=sn, stem=stem, n_epochs=len(eps), n_channels=nch, n_samples=int(X.shape[0]), dur_s=dur, roundtrip=rt, mne_ok=mok, n_values_not_exact=ninex))
        subs.append(sub); secs += dur
        print(stem, X.shape, "rt", rt, "mne", mok, "inexact", ninex, flush=True)
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a); the channel map of the grid is the release field 'grid' (sourcedata).",
                      group_fn=lambda n: "grid", spatial_ref="none: the release gives a grid channel map, not coordinates")
    SD = os.path.join(OUT, "sourcedata", "figshare-7633418"); os.makedirs(SD, exist_ok=True); src_ok = True
    for fn in ("S1_data.mat", "S2_data.mat"):
        src_ok &= copy_scrubbed_mat(f"{ROGS}/{fn}", os.path.join(SD, fn))
    shutil.copyfile(f"{ROGS}/info.txt", os.path.join(SD, "info.txt"))
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "species", "release_title"], [[s_, "homo sapiens", f"Subject {s_[-1]}"] for s_ in subs])
    wjson(os.path.join(OUT, "participants.json"), {"species": {"Description": "species"}, "release_title": {"Description": "release field title"}})
    hrs = secs / 3600
    lic = "The record is openly released under CC-BY-4.0 (figshare licence field: \"CC BY 4.0\")."
    priv = priv_text("figshare record 10.6084/m9.figshare.7633418.v4 (human subjects S1 and S2 only)", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Human submillimetre micro-ECoG, unlabelled 2 s windows (Rogers et al. 2019; figshare 7633418, S1 and S2) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative", "License": "CC-BY-4.0",
        "Authors": ["Nicholas Rogers", "John Hermiz", "Mehran Ganji", "Erik Kaestner", "Kıvılcım Kılıç", "Lorraine Hossain", "Martin Thunemann", "Daniel R Cleary", "Bob S Carter", "David Barba", "Anna Devor", "Eric Halgren", "Shadi A Dayeh", "Vikash Gilja"],
        "HowToAcknowledge": "Cite the figshare record doi:10.6084/m9.figshare.7633418 (Rogers N, 2019) and Rogers N et al., 'Correlation Structure in Micro-ECoG Recordings is Described by Spatially Coherent Components', PLoS Comput Biol 2019, doi:10.1371/journal.pcbi.1006769.",
        "ReferencesAndLinks": ["https://doi.org/10.6084/m9.figshare.7633418.v4", "https://doi.org/10.1371/journal.pcbi.1006769"],
        "SourceDatasets": [{"DOI": "doi:10.6084/m9.figshare.7633418.v4", "URL": "https://figshare.com/articles/dataset/7633418"}],
        "GeneratedBy": [{"Name": "Authors' preprocessing (Rogers et al. 2019)", "Description": "Downsampled from 20 kHz to 4 kHz, otherwise unfiltered LFP, split into 2.0 s windows (info.txt)."},
                        {"Name": "dep1023e_conv.py", "Description": "Windows concatenated per subject into BrainVision float32; release files in sourcedata/. Code in code/."}]})
    mre = max((q["max_rel_err_f32"] for q in QD), default=0.0)
    open(os.path.join(OUT, "README"), "w").write(f"""# Human submillimetre micro-ECoG, unlabelled 2 s windows (Rogers et al. 2019) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

## THESE ARE 2 s WINDOWS, NOT CONTINUOUS RECORDINGS
The release splits each recording into 2.0 s windows (8001 samples at 4 kHz) without labels or timestamps. Each run here is one
subject's windows concatenated in release order, so it is discontinuous at every window boundary (`RecordingType` = epoched);
whether windows were contiguous or overlapping in the original recording is not stated.

## Source and licence
- figshare: Nicholas Rogers, "Micro-ECoG, unlabeled 2s windows" (version 4, 2019), doi:10.6084/m9.figshare.7633418. Licence
  field of the record: "CC BY 4.0".
- Paper: Rogers N, Hermiz J, Ganji M, Kaestner E, Kılıç K, Hossain L, Thunemann M, Cleary DR, Carter BS, Barba D, Devor A,
  Halgren E, Dayeh SA, Gilja V, "Correlation Structure in Micro-ECoG Recordings is Described by Spatially Coherent Components",
  PLoS Comput Biol 2019, doi:10.1371/journal.pcbi.1006769.
- The record also holds two MOUSE sessions (M1_data.mat, M2_data.mat). They are not human data: they were not downloaded and
  are NOT in this dataset.

## Contents
- 2 human subjects (`sub-S1`, `sub-S2` = release structs S1, S2): {recs[0]['n_epochs']} and {recs[1]['n_epochs']} windows, {recs[0]['n_channels']} and
  {recs[1]['n_channels']} channels, {hrs:.4f} h of window signal in total.
- Release text (info.txt, in sourcedata): "The provided data is the downsampled (from 20 KHz to 4 KHz) unfiltered LFP split into
  2.0 s epochs ... There were experimental tasks and/or changes in anesthesia during the recordings, but the analysis that was
  performed was unstructured which is how the data is being made available." Grids were placed on or near the superior
  temporal gyrus; contact spacing {{SPACING}}.
- Values: float32 BrainVision = float32 cast of the release float64 values (max relative difference {mre:.2e}); the exact
  release values are kept in `sourcedata/figshare-7633418/` (MAT text-header creation day set to 01, data bytes identical).
  Units and reference are not stated (`n/a`); channels.tsv gives the release `refs` channel numbers and the Intan metadata.
- Channel names: release `custom_channel_name` without the hyphen (e.g. `A018`). The grid layout (release field `grid`, viewed
  from above), `plotorder*` and, for S1, the undocumented `trigtype` field are kept in the sourcedata MAT files only.
- `events.tsv`: one `epoch` row per window (index in release order).
""")
    rp = os.path.join(OUT, "README"); t = open(rp).read().replace("{SPACING}", "0.4 mm (release field gridspacing)"); open(rp, "w").write(t)
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, subs, hrs, src_ok, dict(n_epochs=sum(r["n_epochs"] for r in recs))


# ================================================================================================ cao
CAOX = f"{W}/cao-apxj4/extracted/preprocessed_data"
CAO_TASK = {"neg": "negative", "neu": "neutral", "shape": "shape"}


def cao():
    """OSF apxj4 (Cao, Cui, Yan, Zhang, Dang, Zhao, Li, Zhang, Zhang; amygdala subregions, fearful-expression task): EEGLAB epoched
    sets Sub<NN>-<neg|neu|shape>.set/.fdt (1000 Hz, -4.5..0.499 s, 5000 points, float32). The .set files are NOT copied: their
    'history', 'filepath', 'filename' and 'comments' fields contain patient names and recording dates (in the source paths of the
    original Curry files). Only non-identifying fields are used (nbchan, trials, pnts, srate, xmin, chanlocs labels / ref, epoch
    event types and latencies); the .fdt float32 data are written byte-identical as BrainVision IEEE_FLOAT_32 (multiplexed)."""
    sets = sorted(glob.glob(f"{CAOX}/Sub*-*.set"))
    recs, subs, secs = [], {}, 0.0
    meta = []
    for p in sets:
        fn = os.path.basename(p)
        m = re.match(r"^Sub(\d+)-(neg|neu|shape)\.set$", fn); assert m, fn
        sn, cond = int(m.group(1)), m.group(2)
        E = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["EEG"]
        nb, ntr, npt, fs, xmin = int(E.nbchan), int(E.trials), int(E.pnts), float(E.srate), float(E.xmin)
        fdt = p[:-4] + ".fdt"  # EEG.data names the authors' original .fdt; the release ships Sub<NN>-<cond>.fdt next to the .set
        assert os.path.getsize(fdt) == nb * npt * ntr * 4, (fn, os.path.getsize(fdt))
        raw = np.fromfile(fdt, dtype="<f4")
        X = raw.reshape(npt * ntr, nb)
        cl = np.atleast_1d(E.chanlocs)
        lab = [str(c.labels).strip() for c in cl]
        cref = [str(getattr(c, "ref", "")).strip() for c in cl]
        assert len(lab) == nb and len(set(lab)) == nb, (fn, len(lab))
        sub = f"sub-{sn:02d}"
        D = os.path.join(OUT, sub, "ieeg"); os.makedirs(D, exist_ok=True)
        task = CAO_TASK[cond]
        stem = f"{sub}_task-{task}_ieeg"
        X.tofile(os.path.join(D, stem + ".eeg"))
        write_vhdr(os.path.join(D, stem), nb, fs, lab, ["n/a"] * nb, comment=f"dep1023e_conv.py: OSF apxj4 {fn[:-4]}.fdt data written byte-identical ({ntr} epochs x {npt} points, multiplexed float32)")
        same_bytes = open(os.path.join(D, stem + ".eeg"), "rb").read() == open(fdt, "rb").read()
        rr = mne.io.read_raw_brainvision(os.path.join(D, stem + ".vhdr"), preload=True)
        mok = rr.n_times == npt * ntr and (np.allclose(rr.get_data().T, X.astype(np.float64), rtol=1e-6, atol=0) or np.allclose(rr.get_data().T, X.astype(np.float64) * 1e-6, rtol=1e-6, atol=0))
        # cross-check against MNE's EEGLAB epochs reader (independent reading of .set + .fdt)
        try:
            ep = mne.io.read_epochs_eeglab(p, verbose="ERROR")
            g = ep.get_data()  # epochs x ch x times (V if units were assumed uV)
            ref_ = X.reshape(ntr, npt, nb).transpose(0, 2, 1).astype(np.float64)
            mne_eeglab_ok = bool(g.shape == ref_.shape and (np.allclose(g, ref_, rtol=1e-6, atol=0) or np.allclose(g, ref_ * 1e-6, rtol=1e-6, atol=0)))
        except Exception as e:
            mne_eeglab_ok = f"reader error: {type(e).__name__}"
        QD.append(dict(stem=stem, max_rel_err_f32=0.0, bytes_identical_to_fdt=same_bytes))
        epo = np.atleast_1d(E.epoch)
        ev = []
        for i, e in enumerate(epo):
            t0 = i * npt / fs
            ev.append([round(t0, 6), round(npt / fs, 6), "epoch", "n/a", i + 1, "n/a", i * npt])
            ty = np.atleast_1d(e.eventtype); la = np.atleast_1d(e.eventlatency)
            for t_, l_ in zip(ty, la):
                lat = float(np.asarray(l_).ravel()[0]) / 1000.0  # EEGLAB epoch event latency in ms relative to time 0
                ev.append([round(t0 + lat - xmin, 6), 0, "event", s_(t_), i + 1, round(lat, 6), int(round(i * npt + (lat - xmin) * fs))])
        ev.sort(key=lambda r: (r[0], r[2] != "epoch"))
        wtsv(os.path.join(D, stem.replace("_ieeg", "_events") + ".tsv"), ["onset", "duration", "trial_type", "value", "epoch_index", "latency_in_epoch_s", "sample"], ev)
        rows = [[l, "SEEG", "n/a", "n/a", "n/a", fs, f"common (EEG.ref 'Common'); chanlocs.ref '{r}'", re.match(r"^([A-Za-z]+[0-9]*'?)-", l).group(1) if re.match(r"^[A-Za-z]+[0-9]*'?-", l) else "n/a",
                 "good", "n/a", "label as released"] for l, r in zip(lab, cref)]
        wtsv(os.path.join(D, stem.replace("_ieeg", "_channels") + ".tsv"), COLS, rows)
        dur = npt * ntr / fs
        wjson(os.path.join(D, stem + ".json"), {
            "TaskName": task, "TaskDescription": {"negative": "Fearful-expression faces condition", "neutral": "Neutral-expression faces condition", "shape": "Shape (non-face control) condition"}[task]
            + " of the fearful-expression recognition task (Cao et al.); release set suffix '" + cond + "'. Epochs -4.5 to 0.499 s around the event at time 0.",
            "SamplingFrequency": fs, "PowerLineFrequency": 50,
            "SoftwareFilters": {"AuthorsPreprocessing": {"Description": "release processing chain as named in the release data file names: channel selection, FIR filter (1-190 Hz), notch, common re-reference, epoching, resampling to 1000 Hz, trial cleaning"}},
            "iEEGReference": "common (EEG.ref 'Common')", "iEEGGround": "n/a",
            "iEEGPlacementScheme": "SEEG including amygdala contacts (Cao et al.)", "SEEGChannelCount": nb, "ECOGChannelCount": 0,
            "RecordingType": "epoched", "EpochLength": round(npt / fs, 6), "RecordingDuration": round(dur, 6)})
        recs.append(dict(file=fn, subject=sn, task=task, stem=stem, n_channels=nb, n_epochs=ntr, n_points=npt, sfreq=fs, xmin=xmin, dur_s=dur,
                         bytes_identical=same_bytes, roundtrip=bool(same_bytes), mne_ok=bool(mok), mne_eeglab_ok=mne_eeglab_ok,
                         release_datfile=os.path.basename(str(E.datfile)) if hasattr(E, "datfile") else "", event_types=sorted({r[3] for r in ev if r[2] == "event"})))
        meta.append(dict(file=fn, nbchan=nb, trials=ntr, pnts=npt, srate=fs, xmin=xmin, ref=str(E.ref), chan_labels=lab, chan_ref=cref))
        subs.setdefault(sub, [sn, 0.0, set()]); subs[sub][1] += dur; subs[sub][2].add(nb)
        secs += dur
        print(stem, X.shape, "bytes_identical", same_bytes, "mne", mok, "eeglab", mne_eeglab_ok, flush=True)
    add_electrodes_na(OUT, "No contact coordinates in the release (x, y, z = n/a); names are the release channel labels.",
                      group_fn=lambda n: (re.match(r"^([A-Za-z]+[0-9]*'?)-", n).group(1) if re.match(r"^[A-Za-z]+[0-9]*'?-", n) else "n/a"),
                      spatial_ref="none: the release has no electrode coordinates")
    SD = os.path.join(OUT, "sourcedata", "osf-apxj4"); os.makedirs(SD, exist_ok=True)
    json.dump(meta, open(os.path.join(SD, "release_set_metadata.json"), "w"), indent=0)
    wtsv(os.path.join(OUT, "participants.tsv"), ["participant_id", "release_subject", "n_channels", "epoch_signal_s"],
         [[k, f"Sub{v[0]:02d}", ";".join(map(str, sorted(v[2]))), round(v[1], 3)] for k, v in sorted(subs.items())])
    wjson(os.path.join(OUT, "participants.json"), {"release_subject": {"Description": "subject prefix of the release file names"},
                                                   "n_channels": {"Description": "number of channels in the release sets"},
                                                   "epoch_signal_s": {"Description": "summed duration of all released epochs", "Units": "s"}})
    hrs = secs / 3600
    lic = ("The OSF project states NO licence (node_license empty when read through the OSF API); no redistribution right is "
           "granted, so this copy is restricted to the depositor and NEMAR collaborators and must never be published or shared.")
    priv = priv_text("OSF project apxj4 (https://osf.io/apxj4/)", lic)
    wjson(os.path.join(OUT, "dataset_description.json"), {
        "Name": "Human amygdala subregions, fearful-expression task, preprocessed SEEG epochs (Cao, Zhang et al.; OSF apxj4) - private NEMAR copy, derivative",
        "BIDSVersion": "1.10.0", "DatasetType": "derivative",
        "License": "No licence stated by the source (OSF apxj4); restricted private copy, not for redistribution",
        "Authors": ["Cao D", "Cui J", "Yan X", "Zhang X", "Dang Y", "Zhao H", "Li J", "Zhang J", "Zhang Y"],
        "HowToAcknowledge": "Cite the OSF project https://osf.io/apxj4/ and Cao D et al., 'Functional specialization and dynamical interaction in human amygdala subregions support fearful-expression recognition', bioRxiv 2025, doi:10.1101/2025.11.16.688165.",
        "ReferencesAndLinks": ["https://osf.io/apxj4/", "https://doi.org/10.1101/2025.11.16.688165"],
        "SourceDatasets": [{"URL": "https://osf.io/apxj4/"}],
        "GeneratedBy": [{"Name": "Authors' EEGLAB preprocessing (Cao et al.)", "Description": "Channel selection, 1-190 Hz FIR filtering, notch, common re-reference, epoching (-4.5 to 0.5 s), resampling to 1000 Hz, trial cleaning (release file names and EEGLAB fields)."},
                        {"Name": "dep1023e_conv.py", "Description": "EEGLAB .fdt float32 data written byte-identical as BrainVision; epoch events from EEG.epoch; release .set files not copied (they contain patient names and dates in path fields). Code in code/."}]})
    open(os.path.join(OUT, "README"), "w").write(f"""# Human amygdala subregions, fearful-expression task: preprocessed SEEG epochs (Cao, Zhang et al.) - PRIVATE NEMAR COPY, DERIVATIVE

{priv}

## LICENCE / ACCESS
No licence is stated on the OSF project (read through the OSF API in October 2026: node_license empty). The data are publicly
downloadable, but without a licence no redistribution right is granted. This copy is therefore RESTRICTED: private NEMAR dataset,
access limited to the depositor and the dataset's NEMAR collaborators; never publish, never change its visibility. Anyone else
should obtain the data from https://osf.io/apxj4/ or from the authors.

## THESE ARE PREPROCESSED EPOCHS, NOT CONTINUOUS RECORDINGS
Each run is one condition of one participant: the released EEGLAB epochs (-4.5 to 0.499 s around the event at time 0, 1000 Hz)
concatenated in release order, so the run is discontinuous at every epoch boundary (`RecordingType` = epoched).

## Source
- OSF project "Human-Amygdala-Subregions-iEEG", https://osf.io/apxj4/ (file preprocessed_data.zip, sha256 checked against OSF).
  Project text: preprocessed data for "Functional specialization and dynamical interaction in human amygdala subregions support
  fearful-expression procesing" (2026).
- Preprint: Cao D, Cui J, Yan X, Zhang X, Dang Y, Zhao H, Li J, Zhang J, Zhang Y, bioRxiv 2025, doi:10.1101/2025.11.16.688165.

## Contents
- {len(subs)} participants (`sub-NN` = release `SubNN`), {len(recs)} runs (`task-negative` / `task-neutral` / `task-shape` = release
  suffixes neg / neu / shape), {sum(r['n_epochs'] for r in recs)} epochs, {hrs:.4f} h of epoch signal in total.
- Values: the release .fdt float32 data, byte-identical (BrainVision IEEE_FLOAT_32; every run compared byte for byte and read back
  with MNE, and the release .set/.fdt pair was read independently with MNE's EEGLAB reader and compared). Units are not stated (`n/a`).
- Channels: labels as released; all channels typed SEEG. Some participants' channels carry Neuroscan cap-template names (FP1, FPZ,
  ...) or plain numbers, as the Curry amplifier inputs were named; the release does not map them to contacts or regions.
  channels.tsv `reference` gives the release EEG.ref ('Common') and each channel's chanlocs.ref.
- `events.tsv`: one `epoch` row per epoch and one `event` row per event inside the epoch (EEGLAB EEG.epoch eventtype / eventlatency;
  `value` = release event code; latency 0 = the time-locking event). The meaning of the codes is not documented in the release.
- `sourcedata/osf-apxj4/release_set_metadata.json`: the non-identifying header fields of every release .set (channels, epochs,
  sampling, references). The release .set files themselves are NOT included: their `history`, `filepath`, `filename` and
  `comments` fields contain patient names and recording dates (paths of the original Curry recordings). The .fdt data are fully
  represented by the BrainVision files.
""")
    open(os.path.join(OUT, ".bidsignore"), "w").write("code/\n")
    return recs, sorted(subs), hrs, True, dict(n_epochs=sum(r["n_epochs"] for r in recs))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fn = {"seg": seg, "sti": sti, "rog": rog, "cao": cao}[MODE]
    recs, subs, hrs, src_ok, extra = fn()
    os.makedirs(os.path.join(OUT, "code"), exist_ok=True)
    for f in (os.path.abspath(__file__), f"{R}/harness/b3w3_common.py"):
        shutil.copy(f, os.path.join(OUT, "code", os.path.basename(f)))
    json.dump(recs, open(os.path.join(OUT, "code", "conversion_report.json"), "w"), indent=0, default=str)
    json.dump(QD, open(os.path.join(OUT, "code", "precision_report.json"), "w"), indent=0, default=str)
    ok = all(r["roundtrip"] and r["mne_ok"] for r in recs) and src_ok
    summ = dict(mode=MODE, runs=len(recs), subjects=subs, n_subjects=len(subs), hours=hrs, rt_all=ok, sourcedata_identical_after_header=src_ok,
                max_rel_err_f32=max((q["max_rel_err_f32"] for q in QD), default=0.0), **extra)
    json.dump(summ, open(os.path.join(OUT, "code", "summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print("CONVERT_DONE" if ok else "CONVERT_RT_FAIL")

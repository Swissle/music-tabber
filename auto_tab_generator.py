#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto Tab Generator (Fast No-Spleeter Version) — Windows-Safe
Generates ASCII guitar tabs (melody + bass) and chord progression from an audio file.
Faster, UTF-8 safe, and fully standalone.
"""
import os
import sys
import argparse
import math
from collections import namedtuple

import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm
import pretty_midi
from scipy.signal import butter, lfilter

# ------------------------------- CONFIG -------------------------------
SAMPLE_RATE = 22050
HOP_LENGTH = 1024  # larger hop = faster (coarser)
STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64]  # E A D G B E
MAX_FRET = 22

Note = namedtuple("Note", ["midi", "start", "end", "velocity"])
Chord = namedtuple("Chord", ["name", "start", "end"])


# ------------------------------- UTILITIES -------------------------------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def hz_to_midi_round(hz):
    if hz is None or np.isnan(hz) or hz <= 0:
        return None
    return int(round(librosa.hz_to_midi(hz)))


def frames_to_time(frames, sr=SAMPLE_RATE, hop_length=HOP_LENGTH):
    return librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)


def butter_lowpass_filter(data, cutoff, fs, order=4):
    """Simple Butterworth low-pass filter using scipy.signal"""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0:
        return data
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return lfilter(b, a, data)


# ------------------------------- PITCH -> NOTES -------------------------------
def extract_notes_from_f0(y, sr=SAMPLE_RATE, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")):
    """Use librosa.pyin to extract F0 and build Note objects (midi,start,end)."""
    try:
        f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=HOP_LENGTH)
    except Exception as e:
        print("Warning: pyin failed:", e)
        return []

    if f0 is None or len(f0) == 0:
        return []

    times = frames_to_time(np.arange(len(f0)), sr=sr, hop_length=HOP_LENGTH)

    notes = []
    cur_midi, cur_start = None, None
    for i, (f, v) in enumerate(zip(f0, voiced_flag)):
        if v:
            m = hz_to_midi_round(f)
            if m is None:
                continue
            if cur_midi is None:
                cur_midi = m
                cur_start = times[i]
            elif m != cur_midi:
                notes.append(Note(midi=cur_midi, start=cur_start, end=times[i], velocity=100))
                cur_midi, cur_start = m, times[i]
        else:
            if cur_midi is not None:
                notes.append(Note(midi=cur_midi, start=cur_start, end=times[i], velocity=100))
                cur_midi = None
                cur_start = None
    if cur_midi is not None:
        notes.append(Note(midi=cur_midi, start=cur_start, end=times[-1], velocity=100))
    return notes


# ------------------------------- CHORD DETECTION -------------------------------
def estimate_chords(y, sr=SAMPLE_RATE, hop_length=HOP_LENGTH):
    """Estimate chord labels from chroma using simple template matching."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    if chroma.size == 0:
        return []
    times = frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop_length)

    major_template = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    minor_template = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0])

    templates, names = [], []
    for root in range(12):
        templates.append(np.roll(major_template, root))
        names.append(librosa.midi_to_note(root + 60, octave=False) + "maj")
        templates.append(np.roll(minor_template, root))
        names.append(librosa.midi_to_note(root + 60, octave=False) + "min")
    templates = np.array(templates)

    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-6
    chroma_norm = chroma / norms

    labels = []
    for t in range(chroma_norm.shape[1]):
        frame = chroma_norm[:, t]
        sims = templates.dot(frame)
        best = int(np.argmax(sims))
        labels.append(names[best])

    chords = []
    if not labels:
        return chords
    cur_label = labels[0]
    cur_start = times[0]
    for i, lab in enumerate(labels[1:], start=1):
        if lab != cur_label:
            chords.append(Chord(name=cur_label, start=cur_start, end=times[i]))
            cur_label = lab
            cur_start = times[i]
    chords.append(Chord(name=cur_label, start=cur_start, end=times[-1]))
    return chords


# ------------------------------- TAB MAPPING -------------------------------
def map_midi_to_guitar_string_fret(midi_note, tuning_midi=STANDARD_TUNING_MIDI, max_fret=MAX_FRET):
    candidates = []
    for s_idx, open_midi in enumerate(tuning_midi):
        fret = midi_note - open_midi
        if 0 <= fret <= max_fret:
            candidates.append((s_idx, int(fret)))
    if not candidates:
        s_idx = len(tuning_midi) - 1
        fret = int(max(0, min(max_fret, midi_note - tuning_midi[s_idx])))
        return (s_idx, fret)
    candidates.sort(key=lambda x: (x[1], -x[0]))
    return candidates[0]


def pad_cell(x):
    if len(x) == 1:
        return x
    elif len(x) == 0:
        return "-"
    else:
        return x[0]


def notes_to_ascii_tab(notes, tuning_midi=STANDARD_TUNING_MIDI, total_duration=None, resolution=0.25):
    if not notes:
        return "No notes detected.\n"
    if total_duration is None:
        total_duration = max(n.end for n in notes)
    cols = max(1, int(math.ceil(total_duration / resolution)))
    strings = [["-" for _ in range(cols)] for _ in range(6)]

    for n in notes:
        if n is None or n.midi is None:
            continue
        start_col = int(round(n.start / resolution))
        if start_col < 0 or start_col >= cols:
            continue
        s_idx, fret = map_midi_to_guitar_string_fret(n.midi, tuning_midi)
        strings[s_idx][start_col] = str(fret)

    header = f"Time resolution: {resolution:.3f}s per column\n"
    tab_lines = [header]
    labels = ['e|', 'B|', 'G|', 'D|', 'A|', 'E|']
    for idx in range(5, -1, -1):
        label = labels[5 - idx]
        line = label + "".join(pad_cell(x) for x in strings[idx]) + "|\n"
        tab_lines.append(line)
    return "".join(tab_lines)


# ------------------------------- MAIN PIPELINE -------------------------------
def process_file(infile, out_dir, resolution=0.25):
    ensure_dir(out_dir)
    print(f"Loading {infile} (sr={SAMPLE_RATE}, hop={HOP_LENGTH}) ...")
    try:
        y, sr = librosa.load(infile, sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        print("Error loading audio:", e)
        return

    if y.size == 0:
        print("Empty audio file.")
        return

    y = y / (np.max(np.abs(y)) + 1e-6)

    print("Performing harmonic-percussive separation...")
    try:
        y_harm, y_perc = librosa.effects.hpss(y)
    except Exception:
        y_harm = y
        y_perc = np.zeros_like(y)

    print("Extracting melody (pyin)...")
    melody_notes = extract_notes_from_f0(y_harm, sr=sr)
    print(f"  melody notes: {len(melody_notes)}")

    print("Extracting bass (low-pass + pyin)...")
    y_low = butter_lowpass_filter(y, cutoff=200, fs=sr)
    bass_notes = extract_notes_from_f0(y_low, sr=sr, fmin=librosa.note_to_hz('E1'), fmax=librosa.note_to_hz('C4'))
    print(f"  bass notes: {len(bass_notes)}")

    print("Estimating chords (chroma)...")
    chords = estimate_chords(y, sr=sr)
    print(f"  chord segments: {len(chords)}")

    total_dur = librosa.get_duration(y=y, sr=sr)

    melody_tab = notes_to_ascii_tab(melody_notes, total_duration=total_dur, resolution=resolution)
    bass_tab = notes_to_ascii_tab(bass_notes, tuning_midi=[28, 33, 38, 43, 47, 52],
                                  total_duration=total_dur, resolution=resolution)

    with open(os.path.join(out_dir, "melody_tab.txt"), "w", encoding="utf-8") as f:
        f.write(melody_tab)
    with open(os.path.join(out_dir, "bass_tab.txt"), "w", encoding="utf-8") as f:
        f.write(bass_tab)
    with open(os.path.join(out_dir, "chords.txt"), "w", encoding="utf-8") as f:
        if not chords:
            f.write("No chords detected.\n")
        else:
            for c in chords:
                # Windows-safe replacements
                name = c.name.replace("♯", "#").replace("♭", "b")
                f.write(f"{c.start:.2f}-{c.end:.2f}: {name}\n")

    print(f"✅ Done — outputs saved in: {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Auto Tab Generator (fast no-spleeter version)")
    p.add_argument("infile", type=str, help="Input audio file (.mp3, .wav, etc.)")
    p.add_argument("--output", "-o", type=str, default="auto_tab_out", help="Output directory")
    p.add_argument("--resolution", "-r", type=float, default=0.25, help="Time resolution in seconds per column")
    args = p.parse_args()

    if not os.path.exists(args.infile):
        print("Input file not found:", args.infile)
        sys.exit(1)

    process_file(args.infile, args.output, resolution=args.resolution)


if __name__ == "__main__":
    main()

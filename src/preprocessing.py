"""Audio preprocessing, deterministic MP3 codec standardization, and Log-Mel extraction."""

import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import warnings
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
WIN_LENGTH = 1024
FMIN = 20
FMAX = 8000
TOP_DB = 80
SKIP_INTRO_SEC = 10
MIN_VALID_RATIO = 0.80
MIN_BOOTSTRAP_SEC = 5.0
SILENCE_RMS_MIN = 1e-4
MIN_MEL_STD_DB = 1.0
MP3_BITRATES = ("128k", "192k", "256k")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".aac")

SOURCE_LABELS: Dict[str, int] = {
    "FakeMusicCaps": 1,
    "Suno AI": 1,
    "SONICS_Suno": 1,
    "SONICS_Udio": 1,
    "Lagu Asli": 0,
    "MTG_Jamendo": 0,
    "FMA_Full": 0,
}

FOLDER_ALIAS_MAP: Dict[str, Tuple[str, int]] = {
    "fakemusiccaps": ("FakeMusicCaps", 1),
    "suno ai": ("Suno AI", 1),
    "sunoai": ("Suno AI", 1),
    "suno": ("Suno AI", 1),
    "sonics_suno": ("SONICS_Suno", 1),
    "sonics_udio": ("SONICS_Udio", 1),
    "lagu asli": ("Lagu Asli", 0),
    "asli": ("Lagu Asli", 0),
    "real": ("Lagu Asli", 0),
    "fma_full": ("FMA_Full", 0),
    "mtg_jamendo": ("MTG_Jamendo", 0),
}


def safe_name(text: str) -> str:
    """Sanitize a track identifier into a filesystem-safe filename."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", str(text)).strip("_")
    return cleaned[:100] if cleaned else "track"


def select_mp3_bitrate(key_seed: str) -> str:
    """Deterministically pick 128k, 192k, or 256k bitrate using an MD5 hash."""
    digest = int(hashlib.md5(str(key_seed).encode("utf-8")).hexdigest(), 16)
    return MP3_BITRATES[digest % len(MP3_BITRATES)]


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode audio to 16 kHz mono float32 via ffmpeg with librosa fallback."""
    if shutil.which("ffmpeg") is not None:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", path,
            "-f", "f32le", "-ac", "1", "-ar", str(sr), "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and len(res.stdout) > 0:
            return np.frombuffer(res.stdout, dtype=np.float32).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(path, sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def load_and_standardize_file(
    path: str,
    key_seed: str,
    sr: int = SAMPLE_RATE,
    standardize_codec: bool = True,
) -> np.ndarray:
    """Decode and re-encode MP3 in RAM pipes to prevent bitrate/codec shortcuts."""
    if not standardize_codec or shutil.which("ffmpeg") is None:
        return load_audio(path, sr=sr)

    bitrate = select_mp3_bitrate(key_seed)
    p1 = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", path,
            "-ar", str(sr), "-ac", "1", "-b:a", bitrate, "-f", "mp3", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
            "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
        ],
        stdin=p1.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if p1.stdout is not None:
        p1.stdout.close()
    out_bytes, _ = p2.communicate()
    p1.wait()
    if p2.returncode == 0 and len(out_bytes) > 0:
        return np.frombuffer(out_bytes, dtype=np.float32).copy()
    return load_audio(path, sr=sr)


def standardize_mp3_codec(
    y: np.ndarray,
    sr: int,
    key_seed: str,
    standardize_codec: bool = True,
) -> np.ndarray:
    """Apply deterministic MP3 re-encoding to an in-memory float32 waveform."""
    if not standardize_codec or shutil.which("ffmpeg") is None:
        return np.asarray(y, dtype=np.float32)

    bitrate = select_mp3_bitrate(key_seed)
    p1 = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "f32le",
            "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-b:a", bitrate, "-f", "mp3", "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    mp3_bytes, _ = p1.communicate(input=np.asarray(y, dtype=np.float32).tobytes())
    if p1.returncode == 0 and len(mp3_bytes) > 0:
        p2 = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
                "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        pcm_bytes, _ = p2.communicate(input=mp3_bytes)
        if p2.returncode == 0 and len(pcm_bytes) > 0:
            return np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    return np.asarray(y, dtype=np.float32)


def build_mel_basis(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: int = FMIN,
    fmax: int = FMAX,
) -> np.ndarray:
    """Precompute the Slaney Mel filterbank matrix."""
    return librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
    ).astype(np.float32)


def audio_to_log_mel(
    y_chunk: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = 256,
    win_length: int = WIN_LENGTH,
    n_mels: int = N_MELS,
    fmin: int = FMIN,
    fmax: int = FMAX,
    top_db: int = TOP_DB,
    min_mel_std_db: float = MIN_MEL_STD_DB,
    mel_basis: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Convert an audio chunk to Min-Max normalized 128-bin Log-Mel spectrogram."""
    if mel_basis is None:
        mel_basis = build_mel_basis(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    stft_pow = np.abs(
        librosa.stft(y_chunk, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    ) ** 2
    mel = mel_basis @ stft_pow
    mel_db = librosa.power_to_db(mel, top_db=top_db, ref=np.max)
    if float(np.std(mel_db)) < min_mel_std_db:
        return None
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_norm.astype(np.float32)


def extract_segments(
    y: np.ndarray,
    duration_sec: int = 10,
    sr: int = SAMPLE_RATE,
    skip_intro_sec: int = SKIP_INTRO_SEC,
    min_valid_ratio: float = MIN_VALID_RATIO,
    bootstrap_short: bool = True,
    min_bootstrap_sec: float = MIN_BOOTSTRAP_SEC,
    silence_rms_min: float = SILENCE_RMS_MIN,
) -> List[Tuple[int, float, float, np.ndarray]]:
    """Slice waveform into fixed-duration segments with intro skip and short-clip tiling."""
    target_len = int(sr * duration_sec)
    skip_len = int(sr * skip_intro_sec)
    start_pos = skip_len if len(y) > (skip_len + target_len) else 0

    raw_chunks = []
    pos = start_pos
    while pos + target_len <= len(y):
        raw_chunks.append((pos, pos + target_len, y[pos : pos + target_len]))
        pos += target_len

    rem = len(y) - pos
    if not raw_chunks:
        clip = y[start_pos:]
        if len(clip) >= int(target_len * min_valid_ratio):
            clip = np.pad(clip, (0, max(0, target_len - len(clip))), mode="constant")[:target_len]
            raw_chunks.append((start_pos, start_pos + target_len, clip))
        elif bootstrap_short and len(clip) >= int(sr * min_bootstrap_sec):
            reps = int(np.ceil(target_len / len(clip)))
            clip = np.tile(clip, reps)[:target_len]
            raw_chunks.append((start_pos, start_pos + target_len, clip))
    elif rem >= int(target_len * min_valid_ratio):
        tail = y[pos:]
        tail = np.pad(tail, (0, max(0, target_len - len(tail))), mode="constant")[:target_len]
        raw_chunks.append((pos, pos + target_len, tail))

    valid_segments: List[Tuple[int, float, float, np.ndarray]] = []
    for idx, (s_samp, e_samp, chunk) in enumerate(raw_chunks, start=1):
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if rms < silence_rms_min:
            continue
        valid_segments.append((idx, round(s_samp / sr, 2), round(e_samp / sr, 2), chunk))
    return valid_segments


def slice_and_save(
    y: np.ndarray,
    duration_sec: int,
    hop_length: int,
    out_root: str,
    sumber: str,
    generator: str,
    song_id: str,
    label: int,
    file_prefix: Optional[str] = None,
    overwrite: bool = False,
    mel_basis: Optional[np.ndarray] = None,
) -> Tuple[int, List[Dict[str, object]]]:
    """Extract segments, convert to Log-Mel .npy files, and return metadata rows."""
    out_folder = os.path.join(out_root, sumber)
    os.makedirs(out_folder, exist_ok=True)

    clean_id = safe_name(song_id)
    clean_prefix = safe_name(file_prefix) if file_prefix else clean_id
    song_group = f"FMC_{clean_id}" if sumber == "FakeMusicCaps" else f"{sumber}_{clean_id}"

    segments = extract_segments(y, duration_sec=duration_sec, sr=SAMPLE_RATE)
    rows: List[Dict[str, object]] = []
    for part_idx, start_sec, end_sec, chunk in segments:
        fname = f"{clean_prefix}_part{part_idx:02d}.npy"
        fpath = os.path.join(out_folder, fname)
        if not os.path.exists(fpath) or overwrite:
            mel_norm = audio_to_log_mel(chunk, hop_length=hop_length, mel_basis=mel_basis)
            if mel_norm is None:
                continue
            np.save(fpath, mel_norm)
        rows.append({
            "rel_path": f"{sumber}/{fname}",
            "sumber": sumber,
            "generator": generator,
            "song_group": song_group,
            "part": part_idx,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "label": int(label),
        })
    return len(rows), rows


def detect_source_from_path(fpath: str, root: str) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[str], Optional[str]]:
    """Infer dataset source, binary label, generator, song_id, and filename stem."""
    rel = os.path.relpath(fpath, root).replace("\\", "/")
    parts = rel.split("/")
    stem = os.path.splitext(parts[-1])[0]

    for folder in parts[:-1]:
        key = folder.lower().strip()
        if key in FOLDER_ALIAS_MAP:
            sumber, lbl = FOLDER_ALIAS_MAP[key]
            gen = stem[:-12] if (sumber == "FakeMusicCaps" and len(stem) > 12) else sumber
            sid = stem[-11:] if sumber == "FakeMusicCaps" else stem
            return sumber, lbl, gen, sid, stem

    for key, (sumber, lbl) in FOLDER_ALIAS_MAP.items():
        if stem.lower().startswith(key + "_"):
            rest = stem[len(key) + 1 :]
            gen = rest[:-12] if (sumber == "FakeMusicCaps" and len(rest) > 12) else sumber
            sid = rest[-11:] if sumber == "FakeMusicCaps" else rest
            return sumber, lbl, gen, sid, rest

    return None, None, None, None, None


def preprocess_directory(
    input_dir: str,
    out_dir: str,
    mode: str = "10s",
    standardize_codec: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Convert an audio directory tree into .npy Log-Mel spectrograms and metadata.csv."""
    duration_sec = 10 if mode == "10s" else 30
    hop_length = 256 if mode == "10s" else 512
    mel_basis = build_mel_basis()

    audio_files = sorted(
        f for f in glob.glob(os.path.join(input_dir, "**", "*"), recursive=True)
        if os.path.splitext(f)[1].lower() in AUDIO_EXTS
    )
    os.makedirs(out_dir, exist_ok=True)
    all_rows: List[Dict[str, object]] = []

    for fpath in tqdm(audio_files, desc=f"Preprocessing ({mode})"):
        sumber, label, generator, song_id, fprefix = detect_source_from_path(fpath, input_dir)
        if sumber is None or label is None or song_id is None:
            continue
        key_seed = f"{sumber}_{fprefix or song_id}"
        y = load_and_standardize_file(
            fpath, key_seed=key_seed, sr=SAMPLE_RATE, standardize_codec=standardize_codec
        )
        if len(y) < int(SAMPLE_RATE * MIN_BOOTSTRAP_SEC):
            continue
        _, rows = slice_and_save(
            y=y,
            duration_sec=duration_sec,
            hop_length=hop_length,
            out_root=out_dir,
            sumber=sumber,
            generator=generator or sumber,
            song_id=song_id,
            label=label,
            file_prefix=fprefix,
            overwrite=overwrite,
            mel_basis=mel_basis,
        )
        all_rows.extend(rows)

    meta_df = pd.DataFrame(all_rows)
    if len(meta_df) > 0:
        meta_df = meta_df.drop_duplicates(subset=["rel_path"]).reset_index(drop=True)
        meta_df.to_csv(os.path.join(out_dir, "metadata.csv"), index=False)
    return meta_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess audio dataset into Log-Mel .npy segments.")
    parser.add_argument("--input_dir", required=True, help="Root folder containing source audio subfolders.")
    parser.add_argument("--out_dir", required=True, help="Output folder for .npy files and metadata.csv.")
    parser.add_argument("--mode", choices=["10s", "30s"], default="10s", help="Temporal window pipeline.")
    parser.add_argument("--no_codec_std", action="store_true", help="Disable MD5 MP3 codec standardization.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .npy spectrograms.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df_meta = preprocess_directory(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        standardize_codec=not args.no_codec_std,
        overwrite=args.overwrite,
    )
    print(f"Saved {len(df_meta)} segment entries to {os.path.join(args.out_dir, 'metadata.csv')}")

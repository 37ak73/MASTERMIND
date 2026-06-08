"""
MASTERMIND Mastering Engine
Implements Matchering-style reference mastering using numpy/scipy.

Pipeline:
1. Load + resample both tracks to common sample rate
2. Match RMS loudness
3. Match frequency response via FFT-based EQ
4. Apply gentle multiband compression
5. Apply brickwall limiter
6. Export mastered WAV + full analysis report
"""

import numpy as np
from scipy.io import wavfile
from scipy import signal
import io
import struct
import wave


# ─── Audio I/O ────────────────────────────────────────────────────────────────

def load_wav(file_bytes):
    """Load WAV from bytes, return (samples float32 stereo, sample_rate)"""
    buf = io.BytesIO(file_bytes)
    rate, data = wavfile.read(buf)

    # Normalize to float32 [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)

    # Ensure stereo
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    return data, rate


def resample_to(audio, src_rate, dst_rate):
    """Resample audio to target sample rate"""
    if src_rate == dst_rate:
        return audio
    ratio = dst_rate / src_rate
    n_samples = int(len(audio) * ratio)
    resampled = np.zeros((n_samples, 2), dtype=np.float32)
    for ch in range(2):
        resampled[:, ch] = signal.resample(audio[:, ch], n_samples)
    return resampled


def save_wav_bytes(audio, sample_rate):
    """Export float32 stereo audio as 16-bit WAV bytes"""
    # Clip and convert
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, pcm)
    return buf.getvalue()


# ─── Analysis ─────────────────────────────────────────────────────────────────

def get_rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)) + 1e-10)

def to_db(linear):
    return float(20 * np.log10(max(abs(linear), 1e-10)))

def from_db(db):
    return float(10 ** (db / 20))

def get_peak(audio):
    return float(np.max(np.abs(audio)))

def get_stereo_width(audio):
    L, R = audio[:, 0], audio[:, 1]
    mid = (L + R) / 2
    side = (L - R) / 2
    mid_pow = np.mean(mid ** 2)
    side_pow = np.mean(side ** 2)
    return float(side_pow / (mid_pow + side_pow + 1e-10))

def get_loudness_lufs(audio, sr):
    """Simplified LUFS-style integrated loudness (ITU-R BS.1770)"""
    # K-weighting stage 1: high-shelf pre-filter
    # Approximate with a simple high-pass boost
    b_hs = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
    a_hs = np.array([1.0, -1.69065929318241, 0.73248077421585])
    filtered = np.zeros_like(audio)
    for ch in range(2):
        filtered[:, ch] = signal.lfilter(b_hs, a_hs, audio[:, ch])
    # Stage 2: high-pass filter
    b_hp, a_hp = signal.butter(2, 38.0 / (sr / 2), btype='high')
    for ch in range(2):
        filtered[:, ch] = signal.lfilter(b_hp, a_hp, filtered[:, ch])
    # Mean square
    ms = np.mean(filtered ** 2)
    return float(-0.691 + 10 * np.log10(ms + 1e-10))

def get_spectral_bands(audio, sr):
    """Get energy in frequency bands"""
    mono = np.mean(audio, axis=1)
    n_fft = min(65536, len(mono))
    # Use power spectrum
    freqs, psd = signal.welch(mono, sr, nperseg=min(4096, n_fft))

    def band_energy(f_low, f_high):
        mask = (freqs >= f_low) & (freqs < f_high)
        return float(np.mean(psd[mask])) if mask.any() else 0.0

    total = band_energy(20, 20000) + 1e-30
    return {
        'sub_bass':    band_energy(20, 80) / total,
        'bass':        band_energy(80, 250) / total,
        'low_mid':     band_energy(250, 2000) / total,
        'high_mid':    band_energy(2000, 8000) / total,
        'presence':    band_energy(8000, 16000) / total,
        'air':         band_energy(16000, 20000) / total,
    }

def full_analysis(audio, sr):
    rms = get_rms(audio)
    return {
        'rms_db':       to_db(rms),
        'peak_db':      to_db(get_peak(audio)),
        'lufs':         get_loudness_lufs(audio, sr),
        'stereo_width': get_stereo_width(audio),
        'bands':        get_spectral_bands(audio, sr),
        'sample_rate':  sr,
        'duration_sec': len(audio) / sr,
    }


# ─── DSP Processing ───────────────────────────────────────────────────────────

def match_loudness(target, reference):
    """Adjust target gain to match reference RMS"""
    t_rms = get_rms(target)
    r_rms = get_rms(reference)
    gain = r_rms / (t_rms + 1e-10)
    # Clamp to ±18dB
    gain = np.clip(gain, from_db(-18), from_db(18))
    return target * gain, float(to_db(gain))


def design_fir_eq(target_spectrum, ref_spectrum, sr, n_taps=1025):
    """
    Design FIR filter that shapes target spectrum toward reference.
    Uses frequency-domain division then converts to minimum-phase FIR.
    """
    # Compute ratio (ref / target) in log space
    ratio = ref_spectrum / (target_spectrum + 1e-10)
    # Smooth heavily to avoid ringing
    from scipy.ndimage import uniform_filter1d
    ratio_smooth = uniform_filter1d(ratio, size=max(1, len(ratio)//20))
    # Clamp to ±12dB per band
    ratio_smooth = np.clip(ratio_smooth, from_db(-12), from_db(12))
    # Make symmetric for real FIR
    ratio_full = np.concatenate([ratio_smooth, ratio_smooth[-2:0:-1]])
    h = np.real(np.fft.ifft(ratio_full))
    # Window and truncate to n_taps
    h = np.roll(h, n_taps // 2)[:n_taps]
    h *= np.hanning(n_taps)
    return h.astype(np.float32)


def apply_spectral_eq(target, reference, sr):
    """Match frequency response of target to reference"""
    mono_t = np.mean(target, axis=1)
    mono_r = np.mean(reference, axis=1)

    n_fft = 65536
    # Compute magnitude spectra
    T = np.abs(np.fft.rfft(mono_t[:n_fft] if len(mono_t) >= n_fft
                            else np.pad(mono_t, (0, n_fft - len(mono_t)))))
    R = np.abs(np.fft.rfft(mono_r[:n_fft] if len(mono_r) >= n_fft
                            else np.pad(mono_r, (0, n_fft - len(mono_r)))))

    # Build FIR eq kernel
    h = design_fir_eq(T, R, sr)

    # Apply to each channel
    out = np.zeros_like(target)
    for ch in range(2):
        out[:, ch] = signal.fftconvolve(target[:, ch], h, mode='same')

    return out.astype(np.float32)


def multiband_compress(audio, sr):
    """
    3-band compressor: sub/bass, mids, highs
    Gentle settings appropriate for mastering
    """
    # Crossover frequencies
    f_low = 200.0
    f_high = 5000.0
    nyq = sr / 2

    # Design crossover filters
    b_low, a_low = signal.butter(4, f_low / nyq, btype='low')
    b_mid, a_mid = signal.butter(4, [f_low / nyq, f_high / nyq], btype='band')
    b_high, a_high = signal.butter(4, f_high / nyq, btype='high')

    def compress_band(band, threshold_db, ratio, attack_ms, release_ms):
        """RMS compressor on a single band"""
        threshold = from_db(threshold_db)
        attack  = np.exp(-1.0 / (sr * attack_ms / 1000))
        release = np.exp(-1.0 / (sr * release_ms / 1000))
        out = np.zeros_like(band)
        env = 0.0
        for i in range(len(band)):
            level = abs(band[i])
            if level > env:
                env = attack * env + (1 - attack) * level
            else:
                env = release * env + (1 - release) * level
            if env > threshold:
                gain_reduction = threshold + (env - threshold) / ratio
                gain = gain_reduction / (env + 1e-10)
            else:
                gain = 1.0
            out[i] = band[i] * gain
        return out

    result = np.zeros_like(audio)
    for ch in range(2):
        ch_data = audio[:, ch]
        low_band  = signal.filtfilt(b_low,  a_low,  ch_data)
        mid_band  = signal.filtfilt(b_mid,  a_mid,  ch_data)
        high_band = signal.filtfilt(b_high, a_high, ch_data)

        # Compress each band independently
        low_c  = compress_band(low_band,  threshold_db=-18, ratio=2.5, attack_ms=30,  release_ms=200)
        mid_c  = compress_band(mid_band,  threshold_db=-20, ratio=2.0, attack_ms=20,  release_ms=150)
        high_c = compress_band(high_band, threshold_db=-22, ratio=1.8, attack_ms=10,  release_ms=100)

        result[:, ch] = low_c + mid_c + high_c

    return result.astype(np.float32)


def brickwall_limit(audio, ceiling_db=-0.3):
    """True-peak brickwall limiter"""
    ceiling = from_db(ceiling_db)
    out = np.copy(audio)
    # Per-sample gain reduction
    peak_env = np.max(np.abs(out), axis=1)
    gain = np.where(peak_env > ceiling, ceiling / (peak_env + 1e-10), 1.0)
    out[:, 0] *= gain
    out[:, 1] *= gain
    return np.clip(out, -ceiling, ceiling).astype(np.float32)


def adjust_stereo_width(audio, target_width, current_width):
    """Mid-side stereo width adjustment"""
    delta = target_width - current_width
    # Only adjust if difference is significant
    if abs(delta) < 0.05:
        return audio

    L, R = audio[:, 0], audio[:, 1]
    mid  = (L + R) / 2
    side = (L - R) / 2

    # Scale side channel
    if delta > 0:
        side_gain = 1.0 + delta * 1.5  # widen
    else:
        side_gain = max(0.1, 1.0 + delta * 1.5)  # narrow

    side = side * side_gain

    out = np.zeros_like(audio)
    out[:, 0] = mid + side
    out[:, 1] = mid - side
    return out.astype(np.float32)


# ─── Main mastering pipeline ──────────────────────────────────────────────────

def master(target_bytes, reference_bytes):
    """
    Full mastering pipeline.
    Returns: (mastered_wav_bytes, analysis_report_dict)
    """
    # Load
    target_raw, t_sr = load_wav(target_bytes)
    ref_raw, r_sr = load_wav(reference_bytes)

    # Resample to common rate (prefer higher)
    sr = max(t_sr, r_sr)
    if sr > 48000:
        sr = 48000  # Cap at 48kHz for processing speed
    target = resample_to(target_raw, t_sr, sr)
    reference = resample_to(ref_raw, r_sr, sr)

    # Pre-analysis
    pre = full_analysis(target, sr)
    ref_analysis = full_analysis(reference, sr)

    # ── Pipeline ──
    # 1. Gain match
    gained, gain_db = match_loudness(target, reference)

    # 2. Spectral EQ
    equalized = apply_spectral_eq(gained, reference, sr)

    # 3. Multiband compression
    compressed = multiband_compress(equalized, sr)

    # 4. Stereo width
    pre_width = get_stereo_width(compressed)
    ref_width = ref_analysis['stereo_width']
    width_adjusted = adjust_stereo_width(compressed, ref_width, pre_width)

    # 5. Final loudness match after processing
    final_gained, _ = match_loudness(width_adjusted, reference)

    # 6. Brickwall limit
    mastered = brickwall_limit(final_gained, ceiling_db=-0.3)

    # Post-analysis
    post = full_analysis(mastered, sr)

    # Build report
    report = {
        'sample_rate': sr,
        'target': {
            'rms_db':       pre['rms_db'],
            'peak_db':      pre['peak_db'],
            'lufs':         pre['lufs'],
            'stereo_width': pre['stereo_width'],
            'bands':        pre['bands'],
            'duration_sec': pre['duration_sec'],
        },
        'reference': {
            'rms_db':       ref_analysis['rms_db'],
            'peak_db':      ref_analysis['peak_db'],
            'lufs':         ref_analysis['lufs'],
            'stereo_width': ref_analysis['stereo_width'],
            'bands':        ref_analysis['bands'],
        },
        'mastered': {
            'rms_db':       post['rms_db'],
            'peak_db':      post['peak_db'],
            'lufs':         post['lufs'],
            'stereo_width': post['stereo_width'],
            'bands':        post['bands'],
        },
        'processing': {
            'gain_applied_db': gain_db,
            'eq_applied':      True,
            'compression':     True,
            'stereo_adjusted': abs(ref_width - pre_width) > 0.05,
            'limiter_ceiling': -0.3,
        }
    }

    wav_bytes = save_wav_bytes(mastered, sr)
    return wav_bytes, report

"""Tiền xử lý EEG ghi đồng thời trong máy MRI.

Dữ liệu ds003768 là EEG thô 5 kHz, CHƯA khử nhiễu gradient (dù file JSON ghi 250 Hz),
nên pipeline phải tự làm:

1. Khử nhiễu gradient bằng trừ mẫu trung bình (AAS, Allen et al. 2000) khóa theo marker R128.
2. Lọc thông thấp + hạ mẫu.
3. Khử nhiễu tim / ballistocardiogram (BCG) bằng AAS khóa theo đỉnh R của kênh ECG.
4. Lọc 0,5–40 Hz, tham chiếu trung bình, hạ mẫu về 100 Hz.
5. Cắt epoch 30 s tính từ volume fMRI đầu tiên (mốc 0 của bảng nhãn giấc ngủ).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly

log = logging.getLogger(__name__)
mne.set_log_level("ERROR")

EEG_EXCLUDE = ("EOG", "ECG")


@dataclass
class CleanEEG:
    data: np.ndarray          # (n_channels, n_times) float32, µV
    sfreq: float
    ch_names: list[str]
    n_volumes: int            # số marker R128 = số volume fMRI
    qc: dict

    def epochs(self, epoch_sec: float, n_epochs: int) -> np.ndarray:
        """Cắt thành (n_epochs, n_channels, epoch_samples); epoch thiếu dữ liệu bị bỏ."""
        n = int(round(epoch_sec * self.sfreq))
        avail = self.data.shape[1] // n
        k = min(n_epochs, avail)
        return self.data[:, : k * n].reshape(len(self.ch_names), k, n).transpose(1, 0, 2)


def moving_template(segments: np.ndarray, window: int) -> np.ndarray:
    """Mẫu trung bình trượt theo trục 0 (các lần lặp của nhiễu), cửa sổ ``window`` lần lặp.

    segments: (n_rep, ..., L). Trả về cùng shape. Dùng tổng tích lũy nên O(n).
    """
    n = segments.shape[0]
    half = window // 2
    csum = np.cumsum(np.concatenate([np.zeros_like(segments[:1]), segments], axis=0), axis=0)
    idx = np.arange(n)
    lo = np.clip(idx - half, 0, n)
    hi = np.clip(idx + half + 1, 0, n)
    shape = (-1,) + (1,) * (segments.ndim - 1)
    return (csum[hi] - csum[lo]) / (hi - lo).reshape(shape)


def remove_gradient_aas(data: np.ndarray, onsets: np.ndarray, window: int = 21) -> tuple[np.ndarray, dict]:
    """AAS cho nhiễu gradient. ``data`` (n_ch, n_times) đã cắt sao cho onsets[0] == 0."""
    period = int(np.median(np.diff(onsets)))
    n_vol = len(onsets)
    seg = np.stack([data[:, o: o + period] for o in onsets if o + period <= data.shape[1]], axis=0)
    seg = seg.astype(np.float32, copy=False)
    rms_before = float(np.sqrt(np.mean(seg ** 2)))
    seg -= moving_template(seg, window)
    out = data if data.dtype == np.float32 else data.astype(np.float32)   # ghi đè tại chỗ
    for i, o in enumerate(onsets[: seg.shape[0]]):
        out[:, o: o + period] = seg[i]
    rms_after = float(np.sqrt(np.mean(seg ** 2)))
    return out, {"gradient_period": period, "n_volumes": n_vol,
                 "gradient_rms_before": rms_before, "gradient_rms_after": rms_after}


def remove_bcg_aas(data: np.ndarray, r_peaks: np.ndarray, sfreq: float, window: int = 21) -> np.ndarray:
    """AAS cho nhiễu tim: trừ mẫu trung bình các nhịp lân cận, cửa sổ [-0.2, 0.6·RR] quanh đỉnh R."""
    if len(r_peaks) < window:
        return data
    rr = np.median(np.diff(r_peaks))
    pre, post = int(0.2 * sfreq), int(0.6 * rr)
    peaks = r_peaks[(r_peaks - pre >= 0) & (r_peaks + post < data.shape[1])]
    seg = np.stack([data[:, p - pre: p + post] for p in peaks], axis=0)
    seg = seg - moving_template(seg, window)
    out = data.copy()
    for i, p in enumerate(peaks):
        out[:, p - pre: p + post] = seg[i]
    return out


def count_vmrk_volumes(vmrk: str | Path) -> int:
    """Số marker R128 (volume fMRI) ghi trong file .vmrk, kể cả các marker nằm sau điểm cuối của
    dữ liệu .eeg. Một số file .eeg trên OpenNeuro bị cắt cụt (vd. sub-16 sleep run-2: dữ liệu dài
    612 s nhưng có 429 marker tới giây 913); MNE bỏ các marker nằm ngoài dữ liệu, nên số volume
    thật của lần quét phải đếm thẳng trong .vmrk."""
    text = Path(vmrk).read_text(encoding="utf-8", errors="replace")
    return sum(1 for line in text.splitlines() if line.startswith("Mk") and ",R128," in line.replace(" ", ""))


def _fix_header(vhdr: str | Path) -> str:
    """Một số file .vhdr trỏ tới DataFile/MarkerFile sai tên (vd. ``rsub-16_...``).
    Nếu file được trỏ tới không tồn tại, ghi một bản .vhdr sửa tên bên cạnh và dùng bản đó."""
    vhdr = Path(vhdr)
    text = vhdr.read_text(encoding="utf-8", errors="replace")
    fixed, changed = [], False
    for line in text.splitlines():
        for key, ext in (("DataFile=", ".eeg"), ("MarkerFile=", ".vmrk")):
            if line.startswith(key) and not (vhdr.parent / line[len(key):].strip()).exists():
                line, changed = key + vhdr.with_suffix(ext).name, True
        fixed.append(line)
    if not changed:
        return str(vhdr)
    out = vhdr.with_name(vhdr.stem + "_fixed.vhdr")
    out.write_text("\n".join(fixed) + "\n", encoding="utf-8")
    log.warning("%s: sửa tên DataFile/MarkerFile trong header", vhdr.name)
    return str(out)


def preprocess_run(vhdr: str | Path, l_freq: float = 0.5, h_freq: float = 40.0,
                   target_sfreq: float = 100.0, bcg_correction: bool = True) -> CleanEEG:
    raw = mne.io.read_raw_brainvision(_fix_header(vhdr), preload=False, verbose="ERROR")
    sfreq0 = raw.info["sfreq"]
    events, ev_id = mne.events_from_annotations(raw, verbose="ERROR")
    r128 = [v for k, v in ev_id.items() if "R128" in k]
    if not r128:
        raise ValueError(f"{vhdr}: không tìm thấy marker R128")
    onsets = np.sort(events[events[:, 2] == r128[0], 0])
    period = int(np.median(np.diff(onsets)))

    # Cắt dữ liệu: từ volume đầu tiên tới hết volume cuối cùng.
    start, stop = onsets[0], min(onsets[-1] + period, raw.n_times)
    data = np.empty((len(raw.ch_names), stop - start), dtype=np.float32)
    for i in range(len(raw.ch_names)):          # đọc từng kênh để không giữ bản float64 lớn
        data[i] = raw.get_data(picks=[i], start=start, stop=stop, units="uV")[0]
    data, qc = remove_gradient_aas(data, onsets - start)
    ch_names = raw.ch_names
    del raw

    # Lọc chống chồng phổ + hạ mẫu 5000 -> 250 Hz bằng FIR đa pha trên float32 (tiết kiệm RAM:
    # không phải tạo bản sao float64 5 kHz). Sau bước này dữ liệu nhỏ hơn 20 lần.
    factor = int(round(sfreq0 / 250.0))
    data = resample_poly(data, 1, factor, axis=1).astype(np.float32)
    info = mne.create_info(ch_names, sfreq0 / factor, ch_types=[
        "eog" if c == "EOG" else "ecg" if c == "ECG" else "eeg" for c in ch_names])
    r = mne.io.RawArray(data.astype(np.float64) * 1e-6, info, verbose="ERROR")
    del data

    if bcg_correction and "ECG" in ch_names:
        try:
            ecg_events, _, _ = mne.preprocessing.find_ecg_events(r, ch_name="ECG", verbose="ERROR")
            peaks = ecg_events[:, 0] - r.first_samp
            eeg_idx = [i for i, c in enumerate(ch_names) if c not in EEG_EXCLUDE]
            d = r.get_data()
            d[eeg_idx] = remove_bcg_aas(d[eeg_idx], peaks, r.info["sfreq"])
            r._data[:] = d
            qc["n_heartbeats"] = int(len(peaks))
            qc["heart_rate_bpm"] = float(60 * r.info["sfreq"] / np.median(np.diff(peaks)))
        except Exception as e:  # noqa: BLE001
            log.warning("%s: BCG thất bại (%s), bỏ qua", vhdr, e)
            qc["n_heartbeats"] = 0

    r.filter(l_freq, h_freq, picks=["eeg", "eog"], verbose="ERROR")
    r.set_eeg_reference("average", projection=False, verbose="ERROR")
    r.resample(target_sfreq, npad="auto", verbose="ERROR")
    keep = [c for c in ch_names if c != "ECG"]
    r.pick(keep)
    out = (r.get_data() * 1e6).astype(np.float32)
    qc["eeg_sfreq_raw"] = sfreq0
    qc["n_volumes_in_eeg"] = int(len(onsets))
    return CleanEEG(out, target_sfreq, keep, len(onsets), qc)

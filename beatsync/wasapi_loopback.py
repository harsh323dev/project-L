"""Windows WASAPI loopback audio capture using pure ctypes COM bindings.

Captures whatever audio is currently playing through the default Windows
output device (speakers, headphones, Bluetooth, etc.) without requiring any
third-party audio drivers or external Python packages.
"""

from __future__ import annotations

import collections
import ctypes
from ctypes import wintypes
import threading
import time
import uuid
import numpy as np


_COINIT_MULTITHREADED = 0x0
_CLSCTX_ALL = 0x17
_E_RENDER = 0
_E_CONSOLE = 0
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_AUDCLNT_E_DEVICE_INVALIDATED = 0x88890004
_S_OK = 0x0
_AUDCLNT_S_BUFFER_EMPTY = 0x08890001

_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = uuid.UUID("00000003-0000-0010-8000-00aa00389b71").bytes_le
_KSDATAFORMAT_SUBTYPE_PCM = uuid.UUID("00000001-0000-0010-8000-00aa00389b71").bytes_le


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, guid_str: str) -> "_GUID":
        u = uuid.UUID(guid_str)
        return cls(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _fields_ = [
        ("Format", _WAVEFORMATEX),
        ("wValidBitsPerSample", wintypes.WORD),
        ("dwChannelMask", wintypes.DWORD),
        ("SubFormat", ctypes.c_ubyte * 16),
    ]


_CLSID_MMDEVICE_ENUMERATOR = _GUID.from_str("BCDE0395-E52F-467C-8E3D-C4579291692E")
_IID_IMMDEVICE_ENUMERATOR = _GUID.from_str("A95664D2-9614-4F35-A746-DE8DB63617E6")
_IID_IAUDIO_CLIENT = _GUID.from_str("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2")
_IID_IAUDIO_CAPTURE_CLIENT = _GUID.from_str("C8ADBD64-E71E-48a0-A4DE-185C395CD317")


def _vtbl_fn(obj: ctypes.c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


def _com_release(obj: ctypes.c_void_p | None) -> None:
    if obj and obj.value:
        _vtbl_fn(obj, 2, wintypes.ULONG)(obj)


class WasapiLoopbackCapture:
    """Background WASAPI loopback capturer outputting stereo float32 PCM chunks."""

    def __init__(self, max_queue_chunks: int = 64) -> None:
        self._ole32 = ctypes.windll.ole32
        self._queue: collections.deque[np.ndarray] = collections.deque(maxlen=max_queue_chunks)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.sample_rate: int = 44100
        self.channels: int = 2
        self.last_error: str | None = None

    def start(self, timeout: float = 3.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run, name="WasapiLoopback", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def drain_stereo(self) -> np.ndarray | None:
        """Return all queued audio concatenated as shape (N, 2) float32, or None."""
        with self._lock:
            if not self._queue:
                return None
            chunks = list(self._queue)
            self._queue.clear()
        return np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]

    def _push_chunk(self, stereo_f32: np.ndarray) -> None:
        if stereo_f32.size == 0:
            return
        with self._lock:
            self._queue.append(stereo_f32)

    @staticmethod
    def _decode_format(p_wfx: ctypes.POINTER(_WAVEFORMATEX)) -> tuple[int, int, str, int]:
        wfx = p_wfx.contents
        rate = int(wfx.nSamplesPerSec)
        channels = int(wfx.nChannels)
        bits = int(wfx.wBitsPerSample)
        tag = int(wfx.wFormatTag)
        if tag == 0xFFFE:
            ext = ctypes.cast(p_wfx, ctypes.POINTER(_WAVEFORMATEXTENSIBLE)).contents
            sub_bytes = bytes(ext.SubFormat)
            fmt = "float" if sub_bytes == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT else "pcm"
        elif tag == 3:
            fmt = "float"
        else:
            fmt = "pcm"
        return rate, channels, fmt, bits

    @staticmethod
    def _to_stereo_float32(raw_bytes: bytes, n_frames: int, channels: int, fmt: str, bits: int) -> np.ndarray:
        if fmt == "float" and bits == 32:
            arr = np.frombuffer(raw_bytes, dtype=np.float32)
        elif fmt == "pcm" and bits == 16:
            arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        elif fmt == "pcm" and bits == 32:
            arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif fmt == "pcm" and bits == 24:
            u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
            signed = (
                u8[:, 0].astype(np.int32)
                | (u8[:, 1].astype(np.int32) << 8)
                | (u8[:, 2].astype(np.int8).astype(np.int32) << 16)
            )
            arr = signed.astype(np.float32) / 8388608.0
        else:
            return np.zeros((n_frames, 2), dtype=np.float32)

        arr = arr.reshape(n_frames, channels)
        if channels == 2:
            return np.ascontiguousarray(arr, dtype=np.float32)
        if channels == 1:
            return np.repeat(arr, 2, axis=1)
        # Multi-channel (5.1/7.1): use front L/R
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)

    def _open_stream(self):
        p_enum = ctypes.c_void_p()
        hr = self._ole32.CoCreateInstance(
            ctypes.byref(_CLSID_MMDEVICE_ENUMERATOR),
            None,
            _CLSCTX_ALL,
            ctypes.byref(_IID_IMMDEVICE_ENUMERATOR),
            ctypes.byref(p_enum),
        )
        if hr != _S_OK:
            raise OSError(f"CoCreateInstance IMMDeviceEnumerator failed: {hr:#x}")

        p_dev = ctypes.c_void_p()
        p_client = ctypes.c_void_p()
        p_capture = ctypes.c_void_p()
        p_wfx = ctypes.POINTER(_WAVEFORMATEX)()

        try:
            hr = _vtbl_fn(
                p_enum, 4, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
            )(p_enum, _E_RENDER, _E_CONSOLE, ctypes.byref(p_dev))
            if hr != _S_OK:
                raise OSError(f"GetDefaultAudioEndpoint failed: {hr:#x}")

            hr = _vtbl_fn(
                p_dev, 3, ctypes.c_long, ctypes.POINTER(_GUID), wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )(p_dev, ctypes.byref(_IID_IAUDIO_CLIENT), _CLSCTX_ALL, None, ctypes.byref(p_client))
            if hr != _S_OK:
                raise OSError(f"Activate IAudioClient failed: {hr:#x}")

            hr = _vtbl_fn(p_client, 8, ctypes.c_long, ctypes.POINTER(ctypes.POINTER(_WAVEFORMATEX)))(
                p_client, ctypes.byref(p_wfx)
            )
            if hr != _S_OK:
                raise OSError(f"GetMixFormat failed: {hr:#x}")

            rate, channels, fmt, bits = self._decode_format(p_wfx)

            # 16 ms low-latency buffer in 100-ns units
            hr = _vtbl_fn(
                p_client,
                3,
                ctypes.c_long,
                ctypes.c_int,
                wintypes.DWORD,
                ctypes.c_longlong,
                ctypes.c_longlong,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )(p_client, _AUDCLNT_SHAREMODE_SHARED, _AUDCLNT_STREAMFLAGS_LOOPBACK, 160000, 0, p_wfx, None)
            if hr != _S_OK:
                raise OSError(f"IAudioClient::Initialize loopback failed: {hr:#x}")

            hr = _vtbl_fn(
                p_client, 14, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
            )(p_client, ctypes.byref(_IID_IAUDIO_CAPTURE_CLIENT), ctypes.byref(p_capture))
            if hr != _S_OK:
                raise OSError(f"GetService IAudioCaptureClient failed: {hr:#x}")

            hr = _vtbl_fn(p_client, 10, ctypes.c_long)(p_client)  # IAudioClient::Start
            if hr != _S_OK:
                raise OSError(f"IAudioClient::Start failed: {hr:#x}")

            return p_enum, p_dev, p_client, p_capture, p_wfx, rate, channels, fmt, bits
        except Exception:
            if p_wfx:
                self._ole32.CoTaskMemFree(p_wfx)
            _com_release(p_capture)
            _com_release(p_client)
            _com_release(p_dev)
            _com_release(p_enum)
            raise

    def _run(self) -> None:
        self._ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        try:
            while not self._stop_event.is_set():
                handles = None
                try:
                    p_enum, p_dev, p_client, p_capture, p_wfx, rate, channels, fmt, bits = self._open_stream()
                    handles = (p_enum, p_dev, p_client, p_capture, p_wfx)
                    self.sample_rate = rate
                    self.channels = channels
                    self.last_error = None
                    self._ready_event.set()

                    get_next_packet_size = _vtbl_fn(p_capture, 5, ctypes.c_long, ctypes.POINTER(wintypes.UINT))
                    get_buffer = _vtbl_fn(
                        p_capture,
                        3,
                        ctypes.c_long,
                        ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
                        ctypes.POINTER(wintypes.UINT),
                        ctypes.POINTER(wintypes.DWORD),
                        ctypes.POINTER(ctypes.c_uint64),
                        ctypes.POINTER(ctypes.c_uint64),
                    )
                    release_buffer = _vtbl_fn(p_capture, 4, ctypes.c_long, wintypes.UINT)

                    packet_frames = wintypes.UINT()
                    p_data = ctypes.POINTER(ctypes.c_ubyte)()
                    num_frames = wintypes.UINT()
                    flags = wintypes.DWORD()
                    dev_pos = ctypes.c_uint64()
                    qpc_pos = ctypes.c_uint64()
                    block_align = p_wfx.contents.nBlockAlign

                    while not self._stop_event.is_set():
                        hr = get_next_packet_size(p_capture, ctypes.byref(packet_frames))
                        if (hr & 0xFFFFFFFF) == _AUDCLNT_E_DEVICE_INVALIDATED:
                            break
                        if hr != _S_OK:
                            time.sleep(0.005)
                            continue

                        if packet_frames.value == 0:
                            # Low-latency 1.5 ms poll while waiting for next loopback packet
                            time.sleep(0.0015)
                            continue

                        while packet_frames.value > 0 and not self._stop_event.is_set():
                            hr = get_buffer(
                                p_capture,
                                ctypes.byref(p_data),
                                ctypes.byref(num_frames),
                                ctypes.byref(flags),
                                ctypes.byref(dev_pos),
                                ctypes.byref(qpc_pos),
                            )
                            if (hr & 0xFFFFFFFF) == _AUDCLNT_E_DEVICE_INVALIDATED:
                                packet_frames.value = 0
                                break
                            if (hr & 0xFFFFFFFF) == _AUDCLNT_S_BUFFER_EMPTY or num_frames.value == 0:
                                break
                            if hr != _S_OK:
                                break

                            n = int(num_frames.value)
                            if flags.value & _AUDCLNT_BUFFERFLAGS_SILENT:
                                chunk = np.zeros((n, 2), dtype=np.float32)
                            else:
                                raw = ctypes.string_at(p_data, n * block_align)
                                chunk = self._to_stereo_float32(raw, n, channels, fmt, bits)
                            self._push_chunk(chunk)
                            release_buffer(p_capture, num_frames.value)

                            hr = get_next_packet_size(p_capture, ctypes.byref(packet_frames))
                            if hr != _S_OK:
                                break
                except Exception as exc:
                    self.last_error = str(exc)
                    self._ready_event.set()
                    time.sleep(0.5)
                finally:
                    if handles is not None:
                        p_enum, p_dev, p_client, p_capture, p_wfx = handles
                        try:
                            _vtbl_fn(p_client, 11, ctypes.c_long)(p_client)  # Stop
                        except Exception:
                            pass
                        if p_wfx:
                            self._ole32.CoTaskMemFree(p_wfx)
                        _com_release(p_capture)
                        _com_release(p_client)
                        _com_release(p_dev)
                        _com_release(p_enum)
        finally:
            self._ole32.CoUninitialize()

"""Lossless float32 scalar, byte-plane and NSX1 capture storage."""
import gzip
from pathlib import Path
import numpy as np

def encode(raw):
    if len(raw) % 4:
        raise ValueError('Float32 bytes must be divisible by four')
    return np.frombuffer(raw, dtype='uint8').reshape(-1, 4).T.copy().tobytes()


def decode(raw):
    if len(raw) % 4:
        raise ValueError('Invalid byte plane payload')
    return np.frombuffer(raw, dtype='uint8').reshape(4, -1).T.copy().tobytes()


def encode_xor(raw, channels):
    if channels not in (1, 4):
        raise ValueError('Unsupported channels')
    words = np.frombuffer(raw, dtype='<u4')
    delta = words.copy()
    delta[channels:] ^= words[:-channels]
    return b'NSX1' + channels.to_bytes(4, 'little') + encode(delta.tobytes())


def decode_xor_array(payload):
    if payload[:4] != b'NSX1':
        raise ValueError('Invalid NSX1 header')
    channels = int.from_bytes(payload[4:8], 'little')
    if channels not in (1, 4):
        raise ValueError('Invalid channels')
    unshuffled = np.frombuffer(memoryview(payload)[8:], dtype='uint8').reshape(4, -1).T.copy()
    words = unshuffled.view('<u4').reshape(-1, channels)
    np.bitwise_xor.accumulate(words, axis=0, out=words)
    return words.view('<f4').reshape(-1)


def decode_xor(payload):
    return decode_xor_array(payload).tobytes()


def read_buffer(directory, name):
    directory = Path(directory)
    paths = [directory / (name + ext) for ext in ('.f32.gz', '.f32s.gz', '.f32x.gz')]
    found = [p for p in paths if p.exists()]
    if len(found) != 1:
        raise ValueError('Missing or ambiguous buffer ' + str(directory / name))
    path = found[0]
    payload = gzip.decompress(path.read_bytes())
    if path.name.endswith('.f32x.gz'):
        return decode_xor(payload)
    if path.name.endswith('.f32s.gz'):
        return decode(payload)
    return payload


def has_buffer(directory, name):
    return any(((Path(directory) / (name + ext)).is_file() for ext in ('.f32.gz', '.f32s.gz', '.f32x.gz')))


def read_array(directory, name):
    directory = Path(directory)
    paths = [directory / (name + ext) for ext in ('.f32.gz', '.f32s.gz', '.f32x.gz')]
    found = [p for p in paths if p.exists()]
    if len(found) != 1:
        raise ValueError('Missing or ambiguous buffer ' + str(directory / name))
    path = found[0]
    payload = gzip.decompress(path.read_bytes())
    if path.name.endswith('.f32x.gz'):
        return decode_xor_array(payload)
    if path.name.endswith('.f32s.gz'):
        payload = decode(payload)
    return np.frombuffer(payload, dtype='<f4')

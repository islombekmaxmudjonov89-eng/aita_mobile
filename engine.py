"""model.tflite (int8 CNN) ni faqat numpy bilan ishga tushiradi."""
import struct, numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
d = open(__file__.replace('engine.py', 'model.tflite'), 'rb').read()
u = lambda f, p: struct.unpack_from('<' + f, d, p)[0]
def table(p):
    v = p - u('i', p); n = u('H', v)
    return lambda i: p + u('H', v+4+2*i) if 4+2*i < n and u('H', v+4+2*i) else 0
ind = lambda p: p + u('I', p)
def arr(p, t):
    if not p: return np.array([])
    s = ind(p); return np.frombuffer(d, t, u('I', s), s+4)
def tables(p):
    s = ind(p); return [table(ind(s+4+4*i)) for i in range(u('I', s))]
model = table(ind(0)); graph = tables(model(2))[0]
buffers = tables(model(4)); tensors = tables(graph(0))
codes = [u('b', c(0)) for c in tables(model(1))]
ops = [(codes[u('I', o(0)) if o(0) else 0], arr(o(1), '<i4'), arr(o(2), '<i4')[0]) for o in tables(graph(3))]
def quant(i):
    q = table(ind(tensors[i](4))); s = arr(q(2), '<f4')
    return s, arr(q(3), '<i8')
def const(i):
    t = tensors[i]; kind = u('b', t(1)) if t(1) else 0
    raw = arr(buffers[u('I', t(2))](0), 'u1').view({9: 'i1', 2: '<i4', 0: '<f4'}[kind]).reshape(arr(t(0), '<i4'))
    s, z = quant(i)
    sh = [-1] + [1] * (raw.ndim - 1)
    return (raw - z.reshape(sh)) * s.reshape(sh)
def predict(rgb):
    """rgb: 96x96x3, 0..1. Qaytaradi: 38 ta ehtimollik."""
    s, z = quant(0)
    x = (np.clip(np.round(rgb / s[0] + z[0]), -128, 127) - z[0]) * s[0]
    x = x[None]
    for code, inp, out in ops:
        if code == 3:      # conv 3x3, same, relu
            w, b = const(inp[1]), const(inp[2])
            p = np.pad(x[0], ((1, 1), (1, 1), (0, 0)))
            v = win(p, (3, 3), (0, 1))
            x = np.maximum(np.einsum('hwcij,oijc->hwo', v, w, optimize=True) + b, 0)[None]
        elif code == 17:   # maxpool 2x2
            n, h, w_, c = x.shape
            x = x.reshape(n, h//2, 2, w_//2, 2, c).max((2, 4))
        elif code == 22: x = x.reshape(1, -1)
        elif code == 9: x = x @ const(inp[1]).T + const(inp[2])
        elif code == 25:
            e = np.exp(x - x.max()); return (e / e.sum())[0]
        else: raise ValueError(f'Nomalum op {code}')
        os_, oz = quant(out)
        x = (np.clip(np.round(x / os_[0] + oz[0]), -128, 127) - oz[0]) * os_[0]

"""Small NumPy oracle for one head. Never materialize long H3 sequences here."""
import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_only(q, k, v, a, b, q_cross, k_cross):
    """Use post-norm, post-RoPE projections. Layout: context, audio, video."""
    assert 0 < a < b < len(q)
    assert q_cross.shape == q[b:].shape and k_cross.shape == k[a:b].shape
    scale = q.shape[-1] ** -0.5
    logits = q @ k.T * scale
    p = softmax(logits)
    out = p @ v
    gate = p[b:, a:b].sum(axis=-1, keepdims=True)
    old = softmax(logits[b:, a:b]) @ v[a:b]
    new = softmax(q_cross @ k_cross.T * scale) @ v[a:b]
    out[b:] += gate * (new - old)
    return out, gate


def merge_rows(codes, scales, down_rotated, up, strength=1.0, mode="ls"):
    """Q/K rows only. Input down matrix already rotated into the ConvRot basis."""
    assert scales.shape == (len(codes), 1) and np.all(scales > 0)
    target = codes * scales + (2 * strength) * (up @ down_rotated)
    if mode not in ("fixed", "max", "ls"):
        raise ValueError(mode)
    if mode == "max":
        scales = np.maximum(abs(target).max(1, keepdims=True), 1e-9) / 127
    quant = np.round(target / scales).clip(-127, 127)
    if mode == "ls":
        for _ in range(2):
            num = (target * quant).sum(1, keepdims=True)
            den = (quant ** 2).sum(1, keepdims=True)
            scales = np.maximum(num / np.maximum(den, 1), 1e-12)
            quant = np.round(target / scales).clip(-127, 127)
    return quant.astype(np.int8), scales


if __name__ == "__main__":
    rng = np.random.default_rng(4568)
    q, k, v = rng.normal(size=(3, 20, 8))
    a, b = 5, 9
    s = q @ k.T / np.sqrt(8)
    baseline = softmax(s) @ v
    y, g = cross_only(q, k, v, a, b, q[b:], k[a:b])
    np.testing.assert_allclose(y, baseline, atol=1e-12)
    qc = q[b:] + 0.15
    kc = k[a:b] * 1.2
    z, g2 = cross_only(q, k, v, a, b, qc, kc)
    keep = np.r_[0:a, b:len(q)]
    other = softmax(s[b:][:, keep]) @ v[keep]
    independent = softmax(qc @ kc.T / np.sqrt(8)) @ v[a:b]
    np.testing.assert_allclose(z[b:], (1-g)*other + g*independent, atol=1e-12)
    np.testing.assert_array_equal(z[:b], y[:b])
    np.testing.assert_array_equal(g, g2)
    assert not np.allclose(z[b:], y[b:])
    x, w = rng.normal(size=(2, 8, 8))
    down = rng.normal(size=(4, 8))
    up = rng.normal(size=(8, 4))
    rot, _ = np.linalg.qr(w)
    np.testing.assert_allclose((up @ down) @ rot, up @ (down @ rot), atol=1e-12)
    np.testing.assert_allclose(x @ w.T + 2*(x @ down.T) @ up.T,
                               x @ (w + 2*up @ down).T, atol=1e-12)
    codes = rng.integers(-127, 128, (8, 8), dtype=np.int8)
    scales = np.ones((8, 1))
    for mode in ("fixed", "max", "ls"):
        c, t = merge_rows(codes, scales, down @ rot, up, mode=mode)
        assert c.dtype == np.int8 and np.all(t > 0)
    c, t = merge_rows(codes, scales, down @ rot, up, strength=0)
    np.testing.assert_allclose(c*t, codes*scales)
    print("OK: original gate, cross-only routing, rotated low-rank update, row quantization")

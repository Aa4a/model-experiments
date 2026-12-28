"""CLEAR window sizes and balanced temporal cuts."""

import math


def model_size(width, height, max_pixels=114870):
    if min(width, height) < 16 or max_pixels < 256:
        raise ValueError("Frame or pixel budget too small")
    scale = min(1, math.sqrt(max_pixels / (width * height)))
    w, h = [
        min(x // 16 * 16, max(16, round(x * scale / 16) * 16)) for x in (width, height)
    ]
    while w * h > max_pixels:
        if w >= h:
            w -= 16
        else:
            h -= 16
    return w, h


def padded_count(count):
    """Return the frame count consumed by the CLEAR temporal windows."""
    if count <= 0:
        raise ValueError("Empty inference interval")
    if count <= 81:
        return max(17, 1 + 4 * math.ceil((count - 1) / 4))
    return 81 + 68 * math.ceil((count - 81) / 68)


def balanced_segments(count, capacity):
    """Fit the fewest near-equal segments, then minimize model padding."""
    if count < 1 or capacity < 17:
        raise ValueError((count, capacity))
    context = 8
    minimum_segments = max(
        1, math.ceil((count - 2 * context) / (capacity - 2 * context))
    )
    for k in range(minimum_segments, count + 1):
        target = count / k
        tolerance = max(4, min(32, int(target * 0.05)))
        costs = {0: (0, 0)}
        parents = []
        for i in range(1, k + 1):
            midpoint = i * target
            if i == k:
                cuts = [count]
            else:
                lo = max(4, math.ceil((midpoint - tolerance) / 4) * 4)
                hi = min(count - 1, math.floor((midpoint + tolerance) / 4) * 4)
                cuts = range(lo, hi + 1, 4)
            next_costs, links = {}, {}
            for end in cuts:
                for start, (work, imbalance) in costs.items():
                    owned = end - start
                    if owned <= 0 or abs(owned - target) > tolerance:
                        continue
                    left, right = max(0, start - context), min(count, end + context)
                    padded = padded_count(right - left)
                    if padded > capacity:
                        continue
                    cost = (work + padded, imbalance + (owned * k - count) ** 2)
                    if end not in next_costs or cost < next_costs[end]:
                        links[end] = (start, left, right, padded)
                        next_costs[end] = cost
            parents.append(links)
            costs = next_costs
            if not costs:
                break
        if count in costs:
            end, parts = count, []
            for links in reversed(parents):
                start, left, right, padded = links[end]
                parts.append(
                    dict(
                        owned_start=start,
                        owned_end=end,
                        source_start=left,
                        source_end=right,
                        padded_frames=padded,
                        context_before=start - left,
                        context_after=right - end,
                        window_padding=padded - (right - left),
                    )
                )
                end = start
            return parts[::-1]
    raise ValueError(f"Cannot cover {count} frames under a {capacity}-frame limit")

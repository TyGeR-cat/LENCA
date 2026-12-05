"""Map geometry for candidates already selected by LENCA."""
from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

import find_route_3 as fr


def map_route(graph, arcs, pending, length, first_mid):
    legs = [np.asarray(fr.arc_coordinates(graph, int(arc))) for arc in arcs]
    position = None
    if not pending:
        position = legs[-1][-1]
    elif not length and len(legs) > 1:
        legs.pop()
        position = legs[-1][-1]
    elif length and (len(legs) > 1 or not first_mid):
        leg = legs[-1]
        edges = fr.compute_edge_lengths(leg[:-1, 0], leg[:-1, 1], leg[1:, 0], leg[1:, 1])
        distance = np.r_[0, np.cumsum(edges)]
        position = [np.interp(length, distance, leg[:, i]) for i in (0, 1)]
        if length < distance[-1]:
            index = np.searchsorted(distance, length, side="right")
            legs[-1] = np.vstack((leg[:index], position))
    return {
        "legs": [leg[:, ::-1].round(7).tolist() for leg in legs],
        "position": [float(position[1]), float(position[0])] if position is not None else None,
        "uncertain": pending and (bool(length) or position is None),
    }


def geometry_batches(graph, segments):
    offsets = graph["geom_off"]
    for start in range(0, len(segments), 32768):
        batch = segments[start:start + 32768]
        a, b = offsets[batch], offsets[batch + 1]
        sizes = b - a
        ends = sizes.cumsum()
        indices = np.repeat(a - (ends - sizes), sizes) + np.arange(ends[-1])
        nodes = graph["geom_nodes"][indices]
        yield batch, graph["node_lon"][nodes], graph["node_lat"][nodes], ends


def segments_in_bounds(graph, south, west, north, east):
    """Return segments whose full polyline lies inside the rectangle."""
    lat, lon = graph["node_lat"], graph["node_lon"]
    inside = ((lat >= south * 1e7) & (lat <= north * 1e7)
              & (lon >= west * 1e7) & (lon <= east * 1e7))
    candidates = np.flatnonzero(inside[graph["seg_start"]] & inside[graph["seg_end"]])
    allowed = np.zeros(len(graph["seg_len"]), dtype=bool)
    for batch, lon, lat, ends in geometry_batches(graph, candidates):
        points_inside = ((lat >= south * 1e7) & (lat <= north * 1e7)
                         & (lon >= west * 1e7) & (lon <= east * 1e7))
        allowed[batch] = np.logical_and.reduceat(points_inside, np.r_[0, ends[:-1]])
    return allowed


def mercator(lat):
    return np.arcsinh(np.tan(np.deg2rad(lat)))


def positions_along_roads(graph, arcs, distance, project, marks):
    """Plot estimates for both travel directions, to the precision of overview pixels."""
    for reverse in (False, True):
        segments = np.unique(arcs[(arcs & 1) == reverse] >> 1)
        for batch, lon, lat, ends in geometry_batches(graph, segments):
            # Longitude is shortened by latitude. Normalize each polyline to
            # the graph's WGS84 length before locating the distance on it.
            dx = np.diff(lon) * np.cos(np.deg2rad(lat[1:] / 1e7))
            dy = np.diff(lat)
            edge_lengths = np.hypot(dx, dy)
            edge_lengths[ends[:-1] - 1] = 0
            cumulative = np.r_[0, edge_lengths.cumsum()]
            starts = np.r_[0, ends[:-1]]
            a, b = cumulative[starts], cumulative[ends - 1]
            fractions = np.clip(distance / np.maximum(graph["seg_len"][batch], 1e-6), 0, 1)
            target = a + (1 - fractions if reverse else fractions) * (b - a)
            right = np.clip(np.searchsorted(cumulative, target, side="right"), starts + 1, ends - 1)
            left = right - 1
            span = cumulative[right] - cumulative[left]
            t = np.divide(target - cumulative[left], span, out=np.zeros_like(target), where=span > 0)
            x, y = project(lon[left] + (lon[right] - lon[left]) * t,
                           lat[left] + (lat[right] - lat[left]) * t)
            marks[y, x] = True


def overview(graph, candidates, pending, length, first_mid):
    """Draw every distinct segment at overview scale, with full regional bounds."""
    k = candidates.shape[1]
    confirmed = candidates[:, :k - 1] if pending else candidates
    active = candidates[:, -1] if pending and (length or k == 1) else np.empty(0, dtype=np.int32)
    used = np.zeros(len(graph["seg_len"]), dtype=bool)
    used[confirmed >> 1] = True
    traveled = np.flatnonzero(used)
    used.fill(False)
    used[active >> 1] = True
    current = np.flatnonzero(used)

    west, south, east, north = np.inf, np.inf, -np.inf, -np.inf
    for segments in (traveled, current):
        for _, lon, lat, _ in geometry_batches(graph, segments):
            west, south = min(west, lon.min()), min(south, lat.min())
            east, north = max(east, lon.max()), max(north, lat.max())
    if not np.isfinite(west):
        return None
    west, south, east, north = (west - 50, south - 50, east + 50, north + 50)
    top, bottom = mercator(np.array([north, south]) / 1e7)
    span_x, span_y = np.deg2rad((east - west) / 1e7), top - bottom
    scale = 1600 / max(span_x, span_y)
    width, height = max(2, round(span_x * scale)), max(2, round(span_y * scale))
    pixels = np.zeros((height, width), dtype=np.uint8)
    marks = np.zeros_like(pixels, dtype=bool)
    lines = []

    def project(lon, lat):
        x = ((lon.astype(float) - west) / (east - west) * (width - 1)).astype(int)
        y = ((top - mercator(lat / 1e7)) / (top - bottom) * (height - 1)).astype(int)
        return np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)

    for segments, color in ((traveled, 1), (current, 2)):
        for _, lon, lat, ends in geometry_batches(graph, segments):
            x, y = project(lon, lat)
            pixels[y, x] = color
            long_edge = (abs(np.diff(x)) > 1) | (abs(np.diff(y)) > 1)
            long_edge[ends[:-1] - 1] = False
            for i in np.flatnonzero(long_edge):
                lines.append(((int(x[i]), int(y[i]), int(x[i + 1]), int(y[i + 1])), color))

    palette = np.array([[0, 0, 0, 0], [33, 84, 197, 210], [8, 137, 144, 210]])
    image = Image.fromarray(palette[pixels].astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for line, color in lines:
        draw.line(line, fill=tuple(palette[color]))

    if not pending or (not length and k > 1):
        last = candidates[:, -2 if pending else -1]
        nodes = np.unique(fr.arc_head(graph, last))
        x, y = project(graph["node_lon"][nodes], graph["node_lat"][nodes])
        marks[y, x] = True
    elif length and not first_mid:
        positions_along_roads(graph, active, length, project, marks)
    if marks.any():
        pixels = np.array(image)
        pixels[marks] = (234, 85, 54, 255)
        image = Image.fromarray(pixels)

    data = BytesIO()
    image.save(data, format="PNG", compress_level=2)
    return {"bounds": [[south / 1e7, west / 1e7], [north / 1e7, east / 1e7]],
            "image": "data:image/png;base64," + b64encode(data.getvalue()).decode("ascii")}

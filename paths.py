"""Pure geometry for drone paths. No drone code here, so it can be tested without a simulator.

Coordinates are PX4's local NED frame: north (m), east (m), down (m; negative = up).
Heading is in degrees, 0 = north, 90 = east (clockwise from above).
Every path is turned into a polyline (list of points) that the follower in drone_actions.py flies along.
"""
import math

SPEED_WORDS = {"slow": 0.7, "medium": 1.5, "fast": 3.0}          # m/s
YAW_RATE_WORDS = {"slow": 10.0, "medium": 20.0, "fast": 40.0}     # deg/s
MEAN_EASE = {"linear": 1.0, "ease_in": 0.625, "ease_out": 0.625, "ease_in_out": 0.727}


def offset_to_ned(origin, heading_deg, offset):
    """Turn {forward, right, up} relative to the drone into an absolute NED point."""
    f = offset.get("forward", 0.0)
    r = offset.get("right", 0.0)
    u = offset.get("up", 0.0)
    h = math.radians(heading_deg)
    n = origin[0] + f * math.cos(h) - r * math.sin(h)
    e = origin[1] + f * math.sin(h) + r * math.cos(h)
    d = origin[2] - u
    return (n, e, d)


def line(start, end):
    return [tuple(start), tuple(end)]


def arc(start, center, radius, degrees, direction="cw", rise=0.0, step_deg=3.0):
    """Arc of a circle around center (n, e), starting from the circle point nearest the drone.
    The first point is the drone's own position, so the drone first flies onto the circle."""
    a0 = math.atan2(start[1] - center[1], start[0] - center[0])
    sign = 1.0 if direction == "cw" else -1.0          # angle grows clockwise seen from above in NED
    n_steps = max(2, int(abs(degrees) / step_deg))
    pts = [tuple(start)]
    for i in range(n_steps + 1):
        f = i / n_steps
        a = a0 + sign * math.radians(degrees) * f
        pts.append((center[0] + radius * math.cos(a), center[1] + radius * math.sin(a), start[2] - rise * f))
    return pts


def curve(start, waypoints, samples_per_segment=20):
    """Smooth Catmull-Rom curve through start and the waypoints (all NED)."""
    p = [tuple(start)] + [tuple(w) for w in waypoints]
    ext = [p[0]] + p + [p[-1]]                         # repeat ends so the curve starts and ends exactly there
    out = [p[0]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for k in range(1, samples_per_segment + 1):
            t = k / samples_per_segment
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in range(3)))
    return out


class Polyline:
    """A path you can ask: 'where am I after s metres, and which way am I going?'"""

    def __init__(self, points):
        self.pts = points
        self.cum = [0.0]
        for a, b in zip(points, points[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.length = self.cum[-1]

    def at(self, s):
        """Point and travel direction (heading deg) after s metres along the path."""
        s = max(0.0, min(s, self.length))
        for i in range(1, len(self.pts)):
            if self.cum[i] >= s and self.cum[i] > self.cum[i - 1]:
                a, b = self.pts[i - 1], self.pts[i]
                f = (s - self.cum[i - 1]) / (self.cum[i] - self.cum[i - 1])
                p = tuple(a[j] + f * (b[j] - a[j]) for j in range(3))
                heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 360 if (b[0], b[1]) != (a[0], a[1]) else None
                return p, heading
        return self.pts[-1], None


def ease_factor(easing, frac):
    """Speed multiplier (0.25..1) along the path, so moves start and stop smoothly."""
    frac = max(0.0, min(1.0, frac))
    if easing == "ease_in":
        return 0.25 + 0.75 * frac
    if easing == "ease_out":
        return 0.25 + 0.75 * (1 - frac)
    if easing == "ease_in_out":
        return 0.25 + 0.75 * math.sin(math.pi * frac)
    return 1.0


def resolve_speed(timing, length, default="medium"):
    """Cruise speed in m/s from a timing dict: a word, a number, or a duration."""
    timing = timing or {}
    easing = timing.get("easing", "ease_in_out")
    if "duration_s" in timing and length > 0:
        return max(0.2, min(5.0, length / timing["duration_s"] / MEAN_EASE[easing])), easing
    sp = timing.get("speed", default)
    return (SPEED_WORDS[sp] if isinstance(sp, str) else float(sp)), easing


def heading_to(frm, to):
    return math.degrees(math.atan2(to[1] - frm[1], to[0] - frm[0])) % 360


def angle_diff(a, b):
    """Shortest signed difference b - a in degrees (-180..180)."""
    return (b - a + 540) % 360 - 180

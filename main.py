#!/usr/bin/env python3
"""Procedurally render an innocent cat beside a knocked-over coffee mug.

Standard library only. The scene is painted with scanline-filled vector
shapes at twice the output resolution, box-downsampled for anti-aliasing,
and encoded as PNG by hand with zlib/struct.
"""

import math
import os
import struct
import sys
import zlib

OUT_W = 1024
OUT_H = 1024
SS = 2  # supersampling factor


def clamp(v, lo=0.0, hi=255.0):
    return lo if v < lo else hi if v > hi else v


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def shade(color, factor):
    return tuple(clamp(c * factor) for c in color)


# ---------------------------------------------------------------- canvas

class Canvas:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.px = bytearray(w * h * 3)

    def span(self, y, x0, x1, color, alpha=1.0):
        """Fill a horizontal span on row y (device pixels)."""
        if y < 0 or y >= self.h:
            return
        x0 = max(0, int(math.ceil(x0)))
        x1 = min(self.w - 1, int(math.floor(x1)))
        if x1 < x0:
            return
        base = (y * self.w + x0) * 3
        n = x1 - x0 + 1
        r, g, b = (int(clamp(color[0])), int(clamp(color[1])),
                   int(clamp(color[2])))
        if alpha >= 0.999:
            self.px[base:base + n * 3] = bytes((r, g, b)) * n
        else:
            ia = 1.0 - alpha
            px = self.px
            for i in range(base, base + n * 3, 3):
                px[i] = int(r * alpha + px[i] * ia)
                px[i + 1] = int(g * alpha + px[i + 1] * ia)
                px[i + 2] = int(b * alpha + px[i + 2] * ia)

    # All shape methods below take coordinates in the 1024 design space.

    def rect(self, x0, y0, x1, y1, color, alpha=1.0, grad=None):
        ya, yb = int(y0 * SS), int(y1 * SS)
        for y in range(ya, yb + 1):
            c = color
            if grad is not None:
                t = (y / SS - y0) / max(1.0, (y1 - y0))
                c = mix(grad[0], grad[1], t)
            self.span(y, x0 * SS, x1 * SS, c, alpha)

    def ellipse(self, cx, cy, rx, ry, color, alpha=1.0, angle=0.0,
                grad=None):
        ca, sa = math.cos(angle), math.sin(angle)
        ext_x = math.sqrt((rx * ca) ** 2 + (ry * sa) ** 2)
        ext_y = math.sqrt((rx * sa) ** 2 + (ry * ca) ** 2)
        y_lo = int((cy - ext_y) * SS)
        y_hi = int((cy + ext_y) * SS)
        # Quadratic coefficients for the rotated ellipse, per row.
        a = (ca / rx) ** 2 + (sa / ry) ** 2
        for y in range(y_lo, y_hi + 1):
            dy = y / SS - cy
            bq = 2.0 * dy * ca * sa * (1.0 / rx ** 2 - 1.0 / ry ** 2)
            cq = dy * dy * ((sa / rx) ** 2 + (ca / ry) ** 2) - 1.0
            disc = bq * bq - 4.0 * a * cq
            if disc < 0:
                continue
            root = math.sqrt(disc)
            xa = cx + (-bq - root) / (2.0 * a)
            xb = cx + (-bq + root) / (2.0 * a)
            c = color
            if grad is not None:
                t = clamp((dy / ry + 1.0) / 2.0, 0.0, 1.0)
                c = mix(grad[0], grad[1], t)
            self.span(y, xa * SS, xb * SS, c, alpha)

    def polygon(self, pts, color, alpha=1.0, grad=None):
        ys = [p[1] for p in pts]
        y_lo, y_hi = int(min(ys) * SS), int(max(ys) * SS)
        n = len(pts)
        y_top, y_bot = min(ys), max(ys)
        for y in range(y_lo, y_hi + 1):
            fy = y / SS
            xs = []
            for i in range(n):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % n]
                if (y1 <= fy < y2) or (y2 <= fy < y1):
                    xs.append(x1 + (fy - y1) * (x2 - x1) / (y2 - y1))
            if len(xs) < 2:
                continue
            xs.sort()
            c = color
            if grad is not None:
                t = clamp((fy - y_top) / max(1.0, y_bot - y_top), 0.0, 1.0)
                c = mix(grad[0], grad[1], t)
            for i in range(0, len(xs) - 1, 2):
                self.span(y, xs[i] * SS, xs[i + 1] * SS, c, alpha)

    def stroke(self, pts, width, color, alpha=1.0):
        """Thick polyline with round joints/caps (stamped circles)."""
        r = width / 2.0
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            dist = math.hypot(x2 - x1, y2 - y1)
            steps = max(1, int(dist / max(1.0, r * 0.45)))
            for s in range(steps + 1):
                t = s / steps
                self.ellipse(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t,
                             r, r, color, alpha)

    def dot(self, cx, cy, r, color, alpha=1.0):
        self.ellipse(cx, cy, r, r, color, alpha)


# ------------------------------------------------------------- path utils

def cubic(p0, p1, p2, p3, steps=28):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        pts.append((
            u ** 3 * p0[0] + 3 * u * u * t * p1[0]
            + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
            u ** 3 * p0[1] + 3 * u * u * t * p1[1]
            + 3 * u * t * t * p2[1] + t ** 3 * p3[1],
        ))
    return pts


def blob(ctrl, steps_per=14):
    """Closed Catmull-Rom blob through control points."""
    pts = []
    n = len(ctrl)
    for i in range(n):
        p0, p1 = ctrl[(i - 1) % n], ctrl[i]
        p2, p3 = ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        for s in range(steps_per):
            t = s / steps_per
            t2, t3 = t * t, t * t * t
            pts.append(tuple(
                0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t
                       + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                       + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in (0, 1)))
    return pts


def arc_pts(cx, cy, rx, ry, a0, a1, steps=40):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * i / steps),
             cy + ry * math.sin(a0 + (a1 - a0) * i / steps))
            for i in range(steps + 1)]


def rounded_rect_pts(x0, y0, x1, y1, r, steps=10):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -math.pi / 2),
                       (x1 - r, y1 - r, 0.0),
                       (x0 + r, y1 - r, math.pi / 2),
                       (x0 + r, y0 + r, math.pi)):
        pts += arc_pts(cx, cy, r, r, a0, a0 + math.pi / 2, steps)
    return pts


# ---------------------------------------------------------------- palette

WALL_TOP = (250, 226, 188)
WALL_BOT = (238, 192, 146)
TABLE_TOP = (196, 132, 84)
TABLE_BOT = (146, 90, 52)
FUR = (238, 150, 66)
FUR_LIGHT = (250, 178, 98)
FUR_DARK = (205, 108, 40)
STRIPE = (186, 92, 34)
CREAM = (255, 240, 216)
PINK = (242, 140, 148)
NOSE = (224, 96, 110)
COFFEE = (74, 42, 24)
COFFEE_HI = (122, 76, 42)
MUG = (38, 132, 140)
MUG_LIGHT = (72, 170, 176)
MUG_DARK = (24, 96, 106)
SHADOW = (96, 54, 30)


# ------------------------------------------------------------------ scene

def draw_background(cv):
    cv.rect(0, 0, 1024, 1024, WALL_TOP, grad=(WALL_TOP, WALL_BOT))
    # Soft window light from the upper left.
    cv.polygon([(0, 0), (430, 0), (760, 660), (0, 660)],
               (255, 244, 205), alpha=0.30)
    cv.polygon([(0, 0), (240, 0), (470, 660), (0, 660)],
               (255, 248, 220), alpha=0.22)
    # Window frame, upper left.
    cv.polygon(rounded_rect_pts(58, 52, 332, 372, 14), (255, 250, 232))
    cv.polygon(rounded_rect_pts(76, 70, 314, 354, 10),
               (196, 224, 228), grad=((214, 236, 236), (168, 208, 216)))
    cv.ellipse(258, 128, 34, 34, (255, 232, 150))          # sun
    cv.ellipse(150, 322, 68, 34, (150, 190, 150))          # hills
    cv.ellipse(262, 332, 48, 26, (128, 176, 138))
    cv.rect(186, 70, 202, 354, (255, 250, 232))
    cv.rect(76, 202, 314, 218, (255, 250, 232))
    cv.polygon(rounded_rect_pts(58, 52, 332, 372, 14), (0, 0, 0), alpha=0.0)
    cv.stroke(rounded_rect_pts(58, 52, 332, 372, 14) + [(58, 66)],
              5, (214, 168, 118), alpha=0.8)
    # Framed picture, upper right: a tiny fish (the cat's alibi portrait).
    cv.polygon(rounded_rect_pts(742, 74, 946, 252, 10), (150, 96, 58))
    cv.polygon(rounded_rect_pts(758, 90, 930, 236, 6), (252, 240, 214))
    cv.ellipse(838, 164, 52, 26, (110, 168, 190))
    cv.polygon([(884, 164), (918, 138), (918, 190)], (92, 148, 172))
    cv.dot(812, 156, 6, (40, 60, 70))
    cv.stroke(arc_pts(800, 170, 14, 10, 0.4, 2.4), 4, (92, 148, 172))
    for bx, by in ((788, 118), (806, 104), (782, 136)):
        cv.stroke(arc_pts(bx, by, 7, 7, 0, 2 * math.pi), 3, (170, 200, 205))
    # Hanging plant, top centre-right.
    cv.stroke([(640, 0), (640, 74)], 4, (140, 100, 66))
    cv.polygon([(596, 74), (684, 74), (668, 128), (612, 128)], (196, 104, 70))
    cv.rect(592, 66, 688, 84, (214, 122, 82))
    for ang, ln in ((-2.6, 66), (-2.0, 84), (-1.4, 92), (-0.8, 80),
                    (-0.3, 62), (-1.7, 58), (-1.1, 66)):
        ex = 640 + ln * math.cos(ang)
        ey = 74 + ln * math.sin(ang) * 0.72
        cv.stroke(cubic((640, 76), (640 + (ex - 640) * 0.4, 44),
                        (ex, ey - 18), (ex, ey)), 9, (96, 156, 96))
        cv.ellipse(ex, ey, 15, 8, (116, 176, 110), angle=ang)
    # Wall tiles hint behind the table line.
    for tx in range(0, 1024, 128):
        cv.stroke([(tx, 560), (tx, 668)], 3, (222, 170, 124), alpha=0.45)
    cv.stroke([(0, 560), (1024, 560)], 3, (222, 170, 124), alpha=0.45)

    # Table.
    cv.rect(0, 664, 1024, 1024, TABLE_TOP, grad=(TABLE_TOP, TABLE_BOT))
    cv.rect(0, 664, 1024, 678, (222, 162, 104))
    for py in (742, 828, 918):
        cv.stroke([(0, py), (1024, py + 10)], 4, (128, 78, 44), alpha=0.5)
    for gx, gy, gl in ((90, 706, 150), (560, 788, 190), (180, 880, 170),
                       (700, 946, 220), (60, 968, 140), (420, 700, 110)):
        cv.stroke(cubic((gx, gy), (gx + gl * 0.3, gy - 5),
                        (gx + gl * 0.7, gy + 5), (gx + gl, gy)),
                  3, (160, 102, 60), alpha=0.55)
    # Warm pool of light on the table.
    for _r, _a in ((470, 0.07), (400, 0.07), (320, 0.07)):
        cv.ellipse(470, 850, _r, _r * 0.36, (255, 214, 150), alpha=_a)


def draw_spill_and_mug(cv):
    # Soft contact shadows.
    cv.ellipse(760, 878, 250, 46, SHADOW, alpha=0.30)
    cv.ellipse(742, 852, 168, 34, SHADOW, alpha=0.28)

    # --- coffee puddle: glossy irregular blob with a trail to the rim ---
    puddle = blob([(798, 842), (862, 820), (930, 830), (968, 862),
                   (950, 902), (892, 930), (812, 934), (748, 916),
                   (722, 884), (744, 854)])
    cv.polygon(puddle, COFFEE, grad=((132, 84, 46), (64, 38, 20)))
    # Lighter inner sheen + window reflection streaks.
    inner = blob([(824, 852), (884, 840), (930, 860), (916, 892),
                  (852, 902), (792, 890), (788, 864)])
    cv.polygon(inner, COFFEE_HI, alpha=0.38)
    cv.stroke(cubic((806, 866), (844, 854), (884, 856), (914, 868)),
              5, (255, 226, 180), alpha=0.42)
    cv.stroke(cubic((828, 894), (858, 888), (886, 890), (900, 898)),
              4, (255, 226, 180), alpha=0.30)
    cv.ellipse(856, 864, 17, 5, (255, 240, 205), alpha=0.5, angle=-0.15)
    # Trail from mug mouth into the puddle.
    cv.polygon(blob([(800, 806), (838, 818), (842, 846), (806, 850),
                     (784, 830)]), COFFEE)
    # Splashes and droplets flung outward.
    for dx, dy, dr in ((986, 824, 11), (962, 782, 8), (700, 916, 10),
                       (664, 876, 7), (1002, 884, 8), (916, 958, 9),
                       (780, 962, 7), (700, 952, 6), (612, 922, 6)):
        cv.ellipse(dx, dy, dr, dr * 0.72, COFFEE)
        cv.dot(dx - dr * 0.3, dy - dr * 0.3, max(1.6, dr * 0.22),
               (255, 226, 180), alpha=0.8)
    # Satellite lobes break up the puddle outline.
    for lx, ly, lrx, lry in ((758, 880, 30, 18), (942, 884, 30, 19),
                             (862, 922, 46, 15)):
        cv.ellipse(lx, ly, lrx, lry, (92, 56, 31), alpha=0.62)

    # --- mug on its side: mouth facing right, toward the spill ---
    # Handle sticking up/back from the body.
    handle = arc_pts(702, 726, 42, 46, math.pi * 0.92, math.pi * 2.02)
    cv.stroke(handle, 25, MUG_DARK)
    cv.stroke(handle, 16, MUG)
    cv.stroke(arc_pts(702, 726, 42, 46, math.pi * 1.18, math.pi * 1.78),
              6, MUG_LIGHT, alpha=0.8)
    # Body: horizontal cylinder, slightly tapered, rounded base at left.
    body = (cubic((622, 742), (640, 716), (700, 706), (772, 712))
            + cubic((772, 712), (812, 716), (826, 742), (826, 776))
            + cubic((826, 776), (826, 812), (810, 838), (768, 844))
            + cubic((768, 844), (696, 850), (638, 842), (622, 814))
            + cubic((622, 814), (612, 790), (612, 764), (622, 742)))
    cv.polygon(body, MUG, grad=(MUG_LIGHT, MUG_DARK))
    # Base disc (left end) with a darker ring.
    cv.ellipse(626, 778, 20, 58, MUG_DARK)
    cv.ellipse(626, 778, 12, 44, shade(MUG_DARK, 0.82))
    # Cream stripe + a little paw-print motif on the body.
    cv.polygon([(678, 720), (704, 718), (704, 840), (678, 842)],
               CREAM, alpha=0.92)
    cv.ellipse(752, 782, 17, 14, CREAM, alpha=0.95)
    for px, py in ((728, 758), (744, 748), (762, 748), (776, 760)):
        cv.ellipse(px, py, 7, 9, CREAM, alpha=0.95)
    # Cylindrical shading: top highlight band, bottom shade band.
    cv.stroke(cubic((636, 736), (700, 722), (772, 724), (812, 742)),
              16, (255, 255, 255), alpha=0.34)
    cv.stroke(cubic((640, 828), (706, 838), (776, 834), (810, 814)),
              14, (10, 50, 58), alpha=0.30)
    # Mouth rim ellipse (right end) with dark coffee still inside.
    cv.ellipse(822, 778, 30, 66, MUG_LIGHT)
    cv.ellipse(824, 778, 24, 58, (240, 248, 244))
    cv.ellipse(826, 780, 19, 50, COFFEE, grad=(COFFEE_HI, (46, 26, 14)))
    cv.ellipse(820, 748, 7, 16, (255, 226, 180), alpha=0.55)
    # A drip escaping the rim, mid-fall, plus one on the body.
    cv.polygon(blob([(848, 824), (856, 842), (852, 856), (842, 856),
                     (838, 840)]), COFFEE)
    cv.dot(846, 846, 2.6, (255, 226, 180), alpha=0.85)
    cv.stroke(cubic((806, 800), (814, 818), (814, 832), (808, 842)),
              7, COFFEE, alpha=0.85)

    # Steam wisps rising from the spill and mug mouth.
    for sx, sy, sway in ((872, 806, 26), (922, 822, -20), (822, 700, 18)):
        pts = cubic((sx, sy), (sx - sway, sy - 52),
                    (sx + sway, sy - 104), (sx - sway * 0.4, sy - 152))
        cv.stroke(pts, 9, (255, 252, 246), alpha=0.20)
        cv.stroke(pts, 4, (255, 252, 246), alpha=0.28)


def draw_cat(cv):
    cx = 402  # cat centre x; mug sits to the right

    # Ground shadow.
    cv.ellipse(cx + 6, 906, 238, 44, SHADOW, alpha=0.32)
    cv.ellipse(cx, 892, 196, 34, SHADOW, alpha=0.30)

    # Tail curled around the right side, tip in front of the paws.
    tail = cubic((cx + 168, 856), (cx + 262, 838), (cx + 268, 752),
                 (cx + 208, 700))
    cv.stroke(tail, 56, FUR_DARK)
    cv.stroke(tail, 44, FUR)
    tail_front = cubic((cx + 196, 884), (cx + 120, 912), (cx + 8, 916),
                       (cx - 84, 900))
    cv.stroke(tail_front, 50, FUR_DARK)
    cv.stroke(tail_front, 38, FUR)
    # Tail stripes + pale tip.
    for tx, ty, ang in ((cx + 238, 790, 0.5), (cx + 222, 736, 0.9),
                        (cx + 128, 900, 1.35), (cx + 52, 908, 1.5)):
        cv.stroke([(tx - 16 * math.sin(ang), ty - 16 * math.cos(ang)),
                   (tx + 16 * math.sin(ang), ty + 16 * math.cos(ang))],
                  13, STRIPE, alpha=0.85)
    cv.stroke(cubic((cx - 40, 908), (cx - 74, 904), (cx - 96, 898),
                    (cx - 108, 892)), 34, CREAM)

    # Haunches (sitting thighs) either side of the body.
    cv.ellipse(cx - 150, 800, 104, 122, FUR_DARK, angle=0.28)
    cv.ellipse(cx + 150, 800, 104, 122, FUR_DARK, angle=-0.28)
    cv.ellipse(cx - 146, 792, 92, 110, FUR, angle=0.28,
               grad=(FUR_LIGHT, FUR))
    cv.ellipse(cx + 146, 792, 92, 110, FUR, angle=-0.28,
               grad=(FUR_LIGHT, FUR))
    # Hind paws peeking out at the base.
    for sgn in (-1, 1):
        cv.ellipse(cx + sgn * 196, 888, 58, 30, FUR_LIGHT, angle=sgn * 0.1)
        for toe in (-22, 0, 22):
            cv.stroke([(cx + sgn * 196 + toe, 872),
                       (cx + sgn * 196 + toe, 892)], 4, STRIPE, alpha=0.7)

    # Body: upright pear shape.
    body = (cubic((cx - 158, 868), (cx - 176, 716), (cx - 138, 584),
                  (cx - 74, 512))
            + cubic((cx - 74, 512), (cx - 30, 472), (cx + 30, 472),
                    (cx + 74, 512))
            + cubic((cx + 74, 512), (cx + 138, 584), (cx + 176, 716),
                    (cx + 158, 868))
            + cubic((cx + 158, 868), (cx + 80, 896), (cx - 80, 896),
                    (cx - 158, 868)))
    cv.polygon(body, FUR, grad=(FUR_LIGHT, FUR_DARK))
    # Side shading + rim light.
    cv.stroke(cubic((cx - 144, 824), (cx - 156, 702), (cx - 124, 592),
                    (cx - 78, 530)), 13, (255, 214, 150), alpha=0.18)
    cv.stroke(cubic((cx + 146, 824), (cx + 156, 708), (cx + 126, 598),
                    (cx + 82, 534)), 13, shade(FUR_DARK, 0.85), alpha=0.22)
    # Cream chest/belly bib.
    bib = (cubic((cx - 84, 856), (cx - 96, 706), (cx - 70, 580),
                 (cx - 30, 522))
           + cubic((cx - 30, 522), (cx, 502), (cx + 30, 522), (cx + 30, 522))
           + cubic((cx + 30, 522), (cx + 70, 580), (cx + 96, 706),
                    (cx + 84, 856))
           + cubic((cx + 84, 856), (cx + 40, 880), (cx - 40, 880),
                    (cx - 84, 856)))
    cv.polygon(bib, CREAM, grad=((255, 246, 226), (244, 222, 188)))
    # Chest fluff zigzags.
    for fy in (596, 648, 700):
        cv.stroke([(cx - 34, fy), (cx - 12, fy + 18), (cx + 10, fy),
                   (cx + 32, fy + 18)], 6, (232, 204, 164), alpha=0.8)
    # Body side stripes.
    for sgn in (-1, 1):
        for sy, ln in ((640, 44), (700, 52), (762, 46)):
            cv.stroke(cubic((cx + sgn * 140, sy),
                            (cx + sgn * (140 - ln * 0.5), sy + 8),
                            (cx + sgn * (140 - ln), sy + 15),
                            (cx + sgn * (134 - ln), sy + 20)),
                      11, STRIPE, alpha=0.7)

    # Front legs: right leg planted, paws neatly together...
    cv.stroke(cubic((cx + 52, 700), (cx + 56, 790), (cx + 54, 846),
                    (cx + 50, 878)), 58, FUR_DARK)
    cv.stroke(cubic((cx + 52, 700), (cx + 56, 790), (cx + 54, 846),
                    (cx + 50, 878)), 48, FUR_LIGHT)
    cv.ellipse(cx + 48, 884, 40, 26, CREAM)
    for toe in (-16, 4):
        cv.stroke([(cx + 48 + toe, 868), (cx + 48 + toe, 890)],
                  4, (206, 168, 128), alpha=0.9)
    # ...left paw raised mid-denial, pad facing the viewer.
    cv.stroke(cubic((cx - 66, 688), (cx - 118, 664), (cx - 146, 626),
                    (cx - 152, 578)), 50, FUR_DARK)
    cv.stroke(cubic((cx - 66, 688), (cx - 118, 664), (cx - 146, 626),
                    (cx - 152, 578)), 40, FUR)
    cv.ellipse(cx - 154, 552, 42, 48, FUR_LIGHT, angle=-0.12)
    cv.ellipse(cx - 154, 566, 20, 16, PINK)                    # main pad
    for px, py in ((-182, 528), (-162, 516), (-140, 516), (-124, 530)):
        cv.ellipse(cx + px, py, 8, 11, PINK)
    cv.stroke(arc_pts(cx - 154, 552, 42, 48, math.pi * 0.7, math.pi * 1.5),
              6, STRIPE, alpha=0.6)

    # ---------------- head ----------------
    hx, hy = cx - 6, 356
    # Ears (behind head), slightly flattened in faux alarm.
    for sgn in (-1, 1):
        ear = blob([(hx + sgn * 128, hy - 96), (hx + sgn * 196, hy - 208),
                    (hx + sgn * 204, hy - 196), (hx + sgn * 178, hy - 66),
                    (hx + sgn * 120, hy - 58)])
        cv.polygon(ear, FUR_DARK)
        inner = blob([(hx + sgn * 140, hy - 92), (hx + sgn * 184, hy - 178),
                      (hx + sgn * 168, hy - 82), (hx + sgn * 132, hy - 74)])
        cv.polygon(inner, PINK, alpha=0.9)
        cv.stroke(cubic((hx + sgn * 150, hy - 104), (hx + sgn * 168, hy - 140),
                        (hx + sgn * 178, hy - 164), (hx + sgn * 186, hy - 182)),
                  5, (255, 226, 220), alpha=0.8)
    # Head with cheek fluff.
    head = blob([(hx, hy - 158), (hx + 108, hy - 140), (hx + 176, hy - 66),
                 (hx + 186, hy + 22), (hx + 152, hy + 104),
                 (hx + 84, hy + 152), (hx, hy + 162), (hx - 84, hy + 152),
                 (hx - 152, hy + 104), (hx - 186, hy + 22),
                 (hx - 176, hy - 66), (hx - 108, hy - 140)])
    cv.polygon(head, FUR, grad=(FUR_LIGHT, FUR))
    cv.ellipse(hx - 96, hy - 78, 96, 74, (255, 220, 160), alpha=0.35)
    cv.ellipse(hx + 132, hy + 70, 54, 76, shade(FUR_DARK, 0.92), alpha=0.18)
    # Forehead tabby stripes (the classic "M").
    for sx, ln, tilt in ((-64, 52, -0.35), (-22, 64, -0.1), (22, 64, 0.1),
                         (64, 52, 0.35)):
        cv.stroke(cubic((hx + sx, hy - 148),
                        (hx + sx + tilt * 30, hy - 148 + ln * 0.5),
                        (hx + sx + tilt * 44, hy - 148 + ln * 0.8),
                        (hx + sx + tilt * 50, hy - 148 + ln)),
                  13, STRIPE, alpha=0.85)
    # Cheek stripes.
    for sgn in (-1, 1):
        for sy, ln in ((6, 46), (44, 40)):
            cv.stroke(cubic((hx + sgn * 178, hy + sy),
                            (hx + sgn * (178 - ln * 0.5), hy + sy + 8),
                            (hx + sgn * (178 - ln), hy + sy + 14),
                            (hx + sgn * (172 - ln), hy + sy + 20)),
                      10, STRIPE, alpha=0.7)
    # Muzzle + chin.
    cv.ellipse(hx - 40, hy + 92, 54, 40, CREAM)
    cv.ellipse(hx + 40, hy + 92, 54, 40, CREAM)
    cv.ellipse(hx, hy + 128, 34, 24, CREAM)
    # Blush.
    cv.ellipse(hx - 118, hy + 74, 30, 16, PINK, alpha=0.38)
    cv.ellipse(hx + 118, hy + 74, 30, 16, PINK, alpha=0.38)

    # Huge innocent eyes, pupils slid away from the mug (to the left).
    for sgn in (-1, 1):
        ex, ey = hx + sgn * 76, hy + 6
        cv.ellipse(ex, ey, 47, 56, (255, 252, 244))
        cv.ellipse(ex, ey, 47, 56, (120, 70, 30), alpha=0.0)
        cv.stroke(arc_pts(ex, ey, 47, 56, math.pi * 1.02, math.pi * 1.98),
                  7, (96, 52, 24))
        # Iris + pupil, offset up-left: "I was looking over there."
        ix, iy = ex - 15, ey - 10
        cv.ellipse(ix, iy, 31, 38, (74, 148, 92),
                   grad=((140, 204, 130), (44, 112, 70)))
        cv.ellipse(ix, iy, 31, 38, (30, 80, 48), alpha=0.0)
        cv.stroke(arc_pts(ix, iy, 31, 38, 0, 2 * math.pi), 4,
                  (34, 84, 52), alpha=0.9)
        cv.ellipse(ix, iy, 16, 24, (26, 20, 18))
        cv.dot(ix - 9, iy - 15, 8, (255, 255, 255))
        cv.dot(ix + 8, iy + 12, 4, (255, 255, 255), alpha=0.9)
        cv.dot(ix + 11, iy - 6, 3, (255, 255, 255), alpha=0.7)
        # Lower lid line.
        cv.stroke(arc_pts(ex, ey + 4, 44, 52, math.pi * 0.18, math.pi * 0.82),
                  4, (170, 104, 52), alpha=0.75)
    # Raised innocent brows.
    for sgn in (-1, 1):
        cv.stroke(arc_pts(hx + sgn * 76, hy - 66, 44, 26,
                          math.pi * 1.12, math.pi * 1.88),
                  8, STRIPE, alpha=0.9)

    # Nose + tiny "who, me?" mouth.
    cv.polygon(blob([(hx - 20, hy + 66), (hx + 20, hy + 66),
                     (hx + 12, hy + 84), (hx, hy + 92), (hx - 12, hy + 84)]),
               NOSE)
    cv.ellipse(hx - 7, hy + 72, 7, 4, (255, 200, 205), alpha=0.9)
    cv.stroke([(hx, hy + 92), (hx, hy + 104)], 5, (150, 80, 60))
    cv.stroke(arc_pts(hx - 16, hy + 100, 17, 13, math.pi * 0.05,
                      math.pi * 0.95), 5, (150, 80, 60))
    cv.stroke(arc_pts(hx + 16, hy + 100, 17, 13, math.pi * 0.05,
                      math.pi * 0.95), 5, (150, 80, 60))
    # One tiny fang of guilt.
    cv.polygon([(hx + 22, hy + 108), (hx + 33, hy + 108), (hx + 27, hy + 126)],
               (255, 252, 244))

    # Whiskers.
    for sgn in (-1, 1):
        for wy, tilt, ln in ((66, -26, 128), (86, -4, 142), (106, 20, 126)):
            cv.stroke(cubic((hx + sgn * 58, hy + wy),
                            (hx + sgn * (58 + ln * 0.4), hy + wy + tilt * 0.3),
                            (hx + sgn * (58 + ln * 0.75), hy + wy + tilt * 0.7),
                            (hx + sgn * (58 + ln), hy + wy + tilt)),
                      4, (255, 248, 232), alpha=0.95)
    # A single coffee drip on the chin fur — the smoking gun.
    cv.ellipse(hx + 56, hy + 116, 7, 10, COFFEE, alpha=0.85, angle=0.4)
    cv.dot(hx + 62, hy + 132, 3.5, COFFEE, alpha=0.85)


def draw_vignette(cv):
    # Gentle corner darkening, built from translucent edge bands.
    for i in range(26):
        t = i / 26.0
        a = 0.055 * (1.0 - t)
        d = i * 7
        cv.rect(0, d, 1024, d + 7, (110, 62, 30), alpha=a)
        cv.rect(0, 1017 - d, 1024, 1024 - d, (110, 62, 30), alpha=a)
        cv.rect(d, 0, d + 7, 1024, (110, 62, 30), alpha=a)
        cv.rect(1017 - d, 0, 1024 - d, 1024, (110, 62, 30), alpha=a)


# ------------------------------------------------------------ PNG output

def downsample(cv):
    """Box-downsample the supersampled canvas to the output size."""
    out = bytearray(OUT_W * OUT_H * 3)
    src, sw = cv.px, cv.w
    inv = 1.0 / (SS * SS)
    for y in range(OUT_H):
        for x in range(OUT_W):
            r = g = b = 0
            for dy in range(SS):
                base = ((y * SS + dy) * sw + x * SS) * 3
                for dx in range(SS):
                    i = base + dx * 3
                    r += src[i]
                    g += src[i + 1]
                    b += src[i + 2]
            o = (y * OUT_W + x) * 3
            out[o] = int(r * inv + 0.5)
            out[o + 1] = int(g * inv + 0.5)
            out[o + 2] = int(b * inv + 0.5)
    return out


def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path, rgb, w, h):
    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)  # filter: none
        raw += rgb[y * stride:(y + 1) * stride]
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(png)
    return len(png)


def main(argv):
    out_path = argv[1] if len(argv) > 1 else "/output/entry.png"
    cv = Canvas(OUT_W * SS, OUT_H * SS)
    draw_background(cv)
    draw_spill_and_mug(cv)
    draw_cat(cv)
    draw_vignette(cv)
    size = write_png(out_path, downsample(cv), OUT_W, OUT_H)
    print(f"wrote {out_path} ({OUT_W}x{OUT_H}, {size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

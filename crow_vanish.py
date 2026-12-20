# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["mediapipe==0.10.21", "numpy<2", "pyvirtualcam", "moderngl", "sounddevice"]
# ///
"""Crow vanish: make the Ram seal or the Shadow Clone cross and burst into crows; do it again to come back.

    uv run crow_vanish.py                 preview window
    uv run crow_vanish.py --virtual       also send to a virtual camera (needs OBS)

Keys: V vanish | R reappear | SPACE recapture background | M mute | Q quit
"""
import argparse
import math
import time

import cv2
import moderngl
import numpy as np

DURATION = 5.2                    # seconds for a full vanish
DISSOLVE_START, DISSOLVE_END = 1.0, 3.2
BACKGROUND_WAIT = 4.0             # time to step out of frame
N_CROWS, N_FEATHERS = 260, 240
RETURN_SPEED = 1.25
BLUR, SHUTTER = 8, 1 / 60          # motion blur samples and length


def smoothstep(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


class HandSeal:
    """Fires for two Naruto signs, each held briefly:
    Ram seal            hands clasped, index and middle fingers pointing up
    Shadow Clone cross  two fingers out on both hands, one pair crossing the other
    The sign must be released before it can fire again."""

    HOLD = 0.3             # seconds the sign must be held
    GRACE = 0.25           # ignore detection dropouts shorter than this
    RELEASE = 0.7          # the sign must be gone this long to re-arm

    def __init__(self, debug=False):
        self.debug, self.last = debug, ""
        self.ready = True
        self.clasped = False       # two hands met and have not separated
        self.seen_at = self.good_at = -10.0
        self.since = None

    @staticmethod
    def two_fingers(h):
        """Is this hand showing index + middle together, others folded?
        Returns (pose, pointing up, base, tip, palm size, text)."""
        palm = np.linalg.norm(h[9] - h[0]) + 1e-6
        index, middle, ring, pinky = (np.linalg.norm(h[i] - h[0]) / palm for i in (8, 12, 16, 20))
        base, tip = (h[5] + h[9]) / 2, (h[8] + h[12]) / 2
        d = tip - base
        gap = np.linalg.norm(h[8] - h[12]) / palm               # wide gap = peace sign
        pose = min(index, middle) > 1.45 and ring < 1.5 and pinky < 1.3 and gap < .5
        angle = math.degrees(math.atan2(d[0], -d[1]))           # 0 = up, 90 = right
        text = f"i{index:.1f} m{middle:.1f} r{ring:.1f} p{pinky:.1f} gap{gap:.1f} {angle:+.0f}deg"
        return pose, abs(angle) < 45, base, tip, palm, text

    @staticmethod
    def crossing(a, b):
        """Do the two finger pairs cross at a clear angle?"""
        (_, _, p, p2, size_a, _), (_, _, q, q2, size_b, _) = a, b
        r, s = p2 - p, q2 - q
        cos = abs(r @ s) / (np.linalg.norm(r) * np.linalg.norm(s) + 1e-6)
        if cos > .77:                                           # less than ~40 degrees apart
            return False
        u = np.linspace(-.2, 1.25, 16)[:, None]
        near = np.linalg.norm((p + u * r)[:, None] - (q + u * s)[None], axis=2).min()
        return near < .3 * max(size_a, size_b)

    def _sign(self, hands, now):
        if not hands:
            if now - self.seen_at > .5:
                self.clasped = False
            return None, "no hands"
        self.seen_at = now
        poses = [self.two_fingers(h) for _, h in hands]
        text = " | ".join(p[-1] for p in poses)
        if len(hands) >= 2:        # left/right labels are unreliable when hands overlap
            a, b = hands[0][1], hands[1][1]
            size = max(np.linalg.norm(h[9] - h[0]) for h in (a, b)) + 1e-6
            palms = np.linalg.norm(a[[0, 5, 9, 17]].mean(0) - b[[0, 5, 9, 17]].mean(0)) / size
            text += f" palms{palms:.1f}"
            same = np.linalg.norm(a - b, axis=1).mean() < .3 * size   # one hand detected twice
            if palms > 1.7:
                self.clasped = False
            elif palms < 1.4 and not same:
                self.clasped = True
            if poses[0][0] and poses[1][0]:
                if self.crossing(*poses[:2]) and .4 < palms < 3:
                    return "Shadow Clone cross", text
        # Clasped hands are often detected as one, so "clasped" is remembered.
        if self.clasped and any(p[0] and p[1] for p in poses):
            return "Ram seal", text
        return None, text

    def update(self, hands, now):
        """hands: list of (side, (21, 2) pixel array)."""
        sign, why = self._sign(hands, now)
        if self.debug and why != self.last:
            print(f"[hands] {sign or '-'}: {why}", flush=True)
            self.last = why
        if sign:
            self.good_at = now
            if self.since is None:
                self.since = now
            if self.ready and now - self.since >= self.HOLD:
                self.ready = False
                if self.debug:
                    print(f"[hands] ACCEPTED {sign}", flush=True)
                return True
        else:
            if now - self.good_at > self.GRACE:
                self.since = None
            if now - self.good_at > self.RELEASE:
                self.ready = True
        return False


class Tracker:
    def __init__(self):
        import mediapipe as mp
        s = mp.solutions
        self.hands = s.hands.Hands(max_num_hands=2, model_complexity=0,
                                   min_detection_confidence=0.7, min_tracking_confidence=0.6)
        self.seg = s.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.face = s.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

    def find_hands(self, rgb):
        h, w = rgb.shape[:2]
        res = self.hands.process(rgb)
        return [(side.classification[0].label, np.array([(p.x * w, p.y * h) for p in r.landmark]))
                for r, side in zip(res.multi_hand_landmarks or [], res.multi_handedness or [])]

    def find_mask(self, rgb):
        small = cv2.resize(rgb, (512, 288))
        m = self.seg.process(small).segmentation_mask
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5))), (0, 0), 2)
        m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]))
        return smoothstep(0.25, 0.7, m).astype(np.float32)

    def find_eyes(self, rgb):
        """[(x, y, radius)] for each iris that is open."""
        h, w = rgb.shape[:2]
        res = self.face.process(rgb).multi_face_landmarks
        if not res:
            return []
        p = np.array([(q.x * w, q.y * h) for q in res[0].landmark])
        eyes = []
        for lid, ring in (((159, 145), range(469, 473)), ((386, 374), range(474, 478))):
            ring = p[list(ring)]
            c = ring.mean(0)
            r = np.linalg.norm(ring - c, axis=1).mean()
            if np.linalg.norm(p[lid[0]] - p[lid[1]]) > r * 0.7:
                eyes.append((c[0], c[1], r))
        return eyes


COMPOSITE = """
#version 330
uniform sampler2D frame, plate, mask, field;
uniform vec2 res; uniform float p, outside, mood, flash, t;
in vec2 uv; out vec4 col;
float h1(vec2 q){ return fract(sin(dot(q, vec2(127.1,311.7)))*43758.5453); }
void main(){
    vec3 bg = texture(plate, uv).rgb, me = texture(frame, uv).rgb;
    // Overlapping feather scales: the highest row that covers this pixel wins.
    float s = res.y/34.0; vec2 px = uv*res; float row = floor(px.y/(s*.5));
    vec2 c = px, d = vec2(0); float id = 0.;
    for (int k = 3; k >= 0; k--) {
        float r = row - float(k), off = mod(r, 2.)*.5;
        vec2 q = vec2((floor(px.x/s - off) + .5 + off)*s, r*s*.5);
        vec2 e = (px - q)/vec2(s*.56, s*1.25);
        if (e.y >= 0. && abs(e.x) < sqrt(max(0., 1. - e.y*e.y*e.y))) { c = q; d = e; id = h1(q); break; }
    }
    float f = texture(field, c/res).r + (id - .5)*.10;
    float front = p*1.35;                       // feathers arrive, then lift off
    float inked = smoothstep(f - .015, f + .03, front);
    float gone  = smoothstep(f + .26, f + .275, front);
    float barb = .5 + .5*sin((d.y*9. + abs(d.x)*7.)*3.);
    float rim = smoothstep(.55, 1., length(d));
    vec3 ink = vec3(.035,.037,.05)*(.7 + .6*id) + vec3(.05,.06,.09)*(1. - abs(d.x))*(1. - d.y)*(.6 + .4*barb) - rim*.03;
    vec3 body = mix(me, max(ink, 0.), inked);
    body += vec3(.5,.04,.02)*inked*(1. - smoothstep(f + .03, f + .10, front))*.5;   // ember edge
    float a = max(texture(mask, uv).r, outside)*(1. - gone);
    vec3 o = mix(bg, body, a);
    float lum = dot(o, vec3(.3,.59,.11));
    float red = smoothstep(.22, .45, o.r - max(o.g, o.b));        // keep the eyes vivid
    o = mix(o, mix(vec3(lum), o, .45)*vec3(.72,.74,.86), mood*(1. - red));
    o *= 1. - mood*.55*smoothstep(.35, .95, length((uv - .5)*vec2(1.15, 1.)));
    o = mix(o, vec3(lum*1.1 + .12, .01, .02), flash);
    col = vec4(clamp(o, 0., 1.), 1.);
}"""

QUAD = """
#version 330
in vec2 pos; out vec2 uv;
void main(){ uv = pos*.5 + .5; gl_Position = vec4(pos, 0, 1); }"""

BIRD_V = """
#version 330
in vec4 vert;                       // x forward, y side, z up, w = wing?
in vec4 start;                      // position, birth time
in vec4 move;                       // velocity, size
in vec4 seed;
uniform float t, aspect, way, finish; uniform int feather;
out vec3 view; out vec4 tint;
const float D = 3.0;
vec3 path(float a){
    if (feather == 1)
        return start.xyz + vec3(sin(a*2.1 + seed.x)*.11*min(a,1.) + move.x*a, -.10*a - .10*a*a + move.y*min(a,.6),
                                cos(a*1.7 + seed.y)*.10*min(a,1.) + move.z*a);
    vec3 w = vec3(sin(a*2.6 + seed.x), sin(a*3.1 + seed.y)*.6, cos(a*2.2 + seed.x))*.13*min(a,1.);
    return start.xyz + move.xyz*(.22*a + .42*a*a) + w;
}
mat3 turn(vec3 k, float a){
    float c = cos(a), s = sin(a); k = normalize(k);
    return mat3(c) + (1.-c)*outerProduct(k,k) + s*mat3(0,k.z,-k.y, -k.z,0,k.x, k.y,-k.x,0);
}
void main(){
    float a = t - start.w;
    vec3 P = path(a), v = vert.xyz; mat3 R;
    if (feather == 1) {
        R = turn(vec3(seed.z - .5, seed.w - .5, .4), seed.x + a*(1.2 + seed.z*2.2))*turn(vec3(0,1,0), seed.y + a*1.6);
    } else {
        float ph = seed.x + a*(15. + seed.z*8.), up = .18 + .72*sin(ph), tip = up - .10 + .60*sin(ph - 1.15);
        if (vert.w > .5) {
            float e = .72, s = abs(v.y), sd = sign(v.y), i = min(s, e), o = max(s - e, 0.);
            v.y = sd*(i*cos(up) + o*cos(tip)); v.z += i*sin(up) + o*sin(tip);
        }
        v.z -= .07*sin(ph);
        vec3 f = normalize((path(a + .02) - P)*way + vec3(1e-5)), side = normalize(cross(vec3(0,1,.25), f));
        float bank = sin(a*2.6 + seed.y)*.7;
        vec3 u = cross(f, side); side = side*cos(bank) + u*sin(bank); u = cross(f, side);
        R = mat3(f, side, u);
    }
    float size = move.w*smoothstep(0., .22, a)*finish;
    vec3 W = P + R*v*size; float w = D - W.z;
    view = W; tint = vec4(seed.zw, vert.x, w);
    if (a <= 0. || D - P.z < .55) { gl_Position = vec4(2,2,2,1); return; }
    const float n = .1, F = 14.;
    gl_Position = vec4(W.x*D/aspect, -W.y*D, (F+n)/(F-n)*w - 2.*F*n/(F-n), w);
}"""

BIRD_F = """
#version 330
in vec3 view; in vec4 tint; out vec4 col;
void main(){
    vec3 E = normalize(vec3(0,0,3) - view), N = normalize(cross(dFdx(view), dFdy(view)));
    if (dot(N,E) < 0.) N = -N;
    vec3 L = normalize(vec3(-.4,.85,.5));
    float dif = max(dot(N,L), 0.), spec = pow(max(dot(N, normalize(L+E)), 0.), 22.), rim = pow(1. - dot(N,E), 3.);
    vec3 c = vec3(.012,.012,.018) + dif*vec3(.040,.044,.062)*(.6 + .8*tint.x) + spec*vec3(.10,.12,.19) + rim*vec3(.030,.034,.055);
    c = mix(c, vec3(.16,.16,.19), smoothstep(3.2, 6.5, tint.w)*.6);        // distance haze
    col = vec4(c, 1);
}"""

MERGE = """
#version 330
uniform sampler2D scene, birds; in vec2 uv; out vec4 col;
void main(){ vec4 b = texture(birds, uv); col = vec4((texture(scene, uv).rgb*(1. - b.a) + b.rgb).bgr, 1); }"""


def crow_mesh():
    tri = []

    def quad(a, b, c, d, wing):
        tri.extend((*p, wing) for p in (a, b, c, a, c, d))

    prof = [(-.62, .02), (-.4, .10), (-.05, .165), (.28, .15), (.46, .105), (.58, .12),
            (.70, .10), (.78, .045), (.90, .030), (1.02, .0)]
    for (x0, r0), (x1, r1) in zip(prof, prof[1:]):
        for k in range(10):
            a, b = k * math.pi / 5, (k + 1) * math.pi / 5
            quad(*[(x, r * math.cos(q), r * math.sin(q)) for x, r, q in
                   ((x0, r0, a), (x1, r1, a), (x1, r1, b), (x0, r0, b))], 0)

    def plume(root, ang, length, width, wing, z=0.):
        """One narrow rounded feather in the x/y plane."""
        d = np.array([math.cos(ang), math.sin(ang)])
        n = np.array([-d[1], d[0]])
        pts = [(root + d * length * u, width * w) for u, w in ((0, .5), (.4, 1), (.8, .85), (.95, .45), (1, .02))]
        for (c0, w0), (c1, w1) in zip(pts, pts[1:]):
            quad((*(c0 - n * w0), z), (*(c1 - n * w1), z), (*(c1 + n * w1), z + .012), (*(c0 + n * w0), z + .012), wing)

    for k in range(-3, 4):                                     # tail fan
        plume(np.array([-.45, k * .02]), math.pi + k * .13, .72 - abs(k) * .05, .055, 0, .01 * abs(k))
    for s in (1, -1):
        lead = lambda u: .30 + .22 * math.sin(u * 2.6)         # arm
        for i in range(8):
            u0, u1 = i / 8, (i + 1) / 8
            y0, y1 = s * (.06 + u0 * .9), s * (.06 + u1 * .9)
            quad((lead(u0), y0, .03), (lead(u1), y1, .03), (lead(u1) - .34, y1, .05), (lead(u0) - .34, y0, .05), 1)
        for i in range(9):                                     # secondaries
            u = i / 8
            plume(np.array([lead(u) - .22, s * (.10 + u * .80)]), s * (math.pi - .05 - u * .35), .46, .075, 1, .04 - .004 * i)
        for i in range(7):                                     # spread primary "fingers"
            u = i / 6
            plume(np.array([lead(1) - .16 + u * .12, s * (.88 + u * .05)]),
                  s * (2.55 - u * 1.12), .62 + .34 * math.sin(u * 2.4), .058, 1, .02 + .006 * i)
    return np.array(tri, np.float32)


def feather_mesh():
    tri = []
    us = np.linspace(0, 1, 9)
    w = .20 * np.sin(np.pi * us ** .75) ** .7 + .012
    for i in range(8):
        for s in (1, -1):
            a, b = us[i], us[i + 1]
            za, zb = .25 * a * a, .25 * b * b
            p = [(a, 0, za), (b, 0, zb), (b - .06, s * w[i + 1], zb + .05), (a - .06, s * w[i], za + .05)]
            tri.extend((*q, 0) for q in (p[0], p[1], p[2], p[0], p[2], p[3]))
    return np.array(tri, np.float32)


class Renderer:
    """GPU side: composite you and the empty room, then draw the 3D flock on top."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ctx = ctx = moderngl.create_standalone_context(require=330)
        tex = lambda n, dt="f1": ctx.texture((w, h), n, dtype=dt)
        self.t_frame, self.t_plate, self.t_mask, self.t_field = tex(3), tex(3), tex(1), tex(1, "f4")
        self.t_scene, self.t_birds, self.t_accum = tex(4), tex(4), tex(4, "f2")
        self.scene, self.single = ctx.framebuffer([self.t_scene]), ctx.framebuffer([self.t_birds])
        self.accum, self.final = ctx.framebuffer([self.t_accum]), ctx.framebuffer([tex(4)])
        self.msaa = ctx.framebuffer([ctx.renderbuffer((w, h), 4, samples=4)],
                                    ctx.depth_renderbuffer((w, h), samples=4))
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32).tobytes())
        self.comp = ctx.program(vertex_shader=QUAD, fragment_shader=COMPOSITE)
        self.merge = ctx.program(vertex_shader=QUAD, fragment_shader=MERGE)
        self.add = ctx.program(vertex_shader=QUAD, fragment_shader="""
            #version 330
            uniform sampler2D src; uniform float k; in vec2 uv; out vec4 col;
            void main(){ col = texture(src, uv)*k; }""")
        self.bird = ctx.program(vertex_shader=BIRD_V, fragment_shader=BIRD_F)
        self.q_comp, self.q_merge, self.q_add = (ctx.vertex_array(p, [(quad, "2f", "pos")])
                                                 for p in (self.comp, self.merge, self.add))
        for i, n in enumerate(("frame", "plate", "mask", "field")):
            self.comp[n] = i
        self.comp["res"] = (w, h)
        self.merge["scene"], self.merge["birds"] = 0, 1
        self.bird["aspect"] = w / h
        self.flocks = []
        for mesh, n in ((crow_mesh(), N_CROWS), (feather_mesh(), N_FEATHERS)):
            inst = ctx.buffer(reserve=n * 48)
            vao = ctx.vertex_array(self.bird, [(ctx.buffer(mesh.tobytes()), "4f", "vert"),
                                               (inst, "4f 4f 4f/i", "start", "move", "seed")])
            self.flocks.append((inst, vao, n))

    def begin(self, mask, plate, seed=None):
        """Plan a new effect from the silhouette in mask."""
        rng, w, h = np.random.default_rng(seed), self.w, self.h
        ys, xs = np.nonzero(mask > 0.5)
        if len(ys) < 500:                                      # nobody found: use the middle
            yy, xx = np.mgrid[0:h, 0:w]
            ys, xs = np.nonzero(((xx - w / 2) / (w * .17)) ** 2 + ((yy - h * .65) / (h * .5)) ** 2 < 1)
        noise = sum(cv2.resize(rng.random((n * 9 // 16 + 1, n), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * k
                    for n, k in ((7, .55), (20, .3), (60, .15)))
        noise = (noise - noise.min()) / (noise.max() - noise.min())
        vert = np.clip((np.arange(h, dtype=np.float32) - ys.min()) / max(np.ptp(ys), 1), 0, 1)
        field = (.62 * vert[:, None] + .38 * noise).astype(np.float32)
        cx, half = xs.mean(), max(np.ptp(xs) / 2, 1)
        with self.ctx:
            self.t_field.write(np.ascontiguousarray(field))
            self.t_plate.write(np.ascontiguousarray(plate[:, :, ::-1]))
            for (buf, _, n), crow in zip(self.flocks, (True, False)):
                i = rng.integers(0, len(ys), n)
                d = np.zeros((n, 12), np.float32)
                d[:, 0] = (xs[i] / w * 2 - 1) * w / h
                d[:, 1] = 1 - 2 * ys[i] / h
                d[:, 2] = rng.uniform(-.1, .15, n)
                # Born just as that patch of feathers lifts off.
                d[:, 3] = DISSOLVE_START + (field[ys[i], xs[i]] + .20) / 1.35 * (DISSOLVE_END - DISSOLVE_START)
                if crow:
                    out = np.clip((xs[i] - cx) / half, -1, 1)
                    d[:, 4] = out * 1.0 + rng.normal(0, .42, n)
                    d[:, 5] = rng.uniform(.15, 1.05, n)
                    d[:, 6] = rng.normal(.1, .75, n)
                    d[:, 7] = rng.uniform(.075, .15, n)
                else:
                    d[:, 4:7] = rng.normal(0, (.10, .16, .10), (n, 3))
                    d[:, 7] = rng.uniform(.035, .085, n)
                d[:, 8:10] = rng.uniform(0, 6.283, (n, 2))
                d[:, 10:] = rng.random((n, 2))
                buf.write(d.tobytes())

    def render(self, frame, mask, t, forward=True):
        ctx = self.ctx
        ease = lambda a, b: float(smoothstep(a, b, t))
        with ctx:
            self.t_frame.write(np.ascontiguousarray(frame[:, :, ::-1]))
            self.t_mask.write((mask * 255).astype(np.uint8).tobytes())
            for i, x in enumerate((self.t_frame, self.t_plate, self.t_mask, self.t_field)):
                x.use(i)
            c = self.comp
            c["p"] = (t - DISSOLVE_START) / (DISSOLVE_END - DISSOLVE_START)
            c["outside"] = 1 - ease(0, .4)
            c["mood"] = ease(0, .5) * (1 - ease(DURATION - 1, DURATION))
            c["flash"] = sum(math.exp(-((t - x) / .06) ** 2) for x in (.45, .80)) * .6
            ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.scene.use()
            self.q_comp.render(moderngl.TRIANGLE_STRIP)

            self.accum.use()
            ctx.clear(0, 0, 0, 0)
            if t > DISSOLVE_START:
                self.bird["way"] = 1. if forward else -1.
                self.bird["finish"] = 1 - ease(DURATION - .6, DURATION - .02)
                for k in range(BLUR):                          # motion blur: average sub-frames
                    self.msaa.use()
                    ctx.enable_only(moderngl.DEPTH_TEST)
                    ctx.clear(0, 0, 0, 0)
                    self.bird["t"] = t + (k / BLUR - .5) * SHUTTER
                    for j, (_, vao, n) in enumerate(self.flocks):
                        self.bird["feather"] = j
                        vao.render(moderngl.TRIANGLES, instances=n)
                    ctx.copy_framebuffer(self.single, self.msaa)
                    self.accum.use()
                    ctx.enable_only(moderngl.BLEND)
                    ctx.blend_func = moderngl.ONE, moderngl.ONE
                    self.t_birds.use(0)
                    self.add["k"] = 1 / BLUR
                    self.q_add.render(moderngl.TRIANGLE_STRIP)
            ctx.enable_only(moderngl.NOTHING)
            self.final.use()
            self.t_scene.use(0)
            self.t_accum.use(1)
            self.q_merge.render(moderngl.TRIANGLE_STRIP)
            raw = self.final.read(components=3, alignment=1)
        return np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3).copy()


def draw_eye(img, x, y, r, t):
    """Sharingan that spins up and becomes a three-bladed Mangekyo."""
    show, morph = float(smoothstep(.05, .3, t)), float(smoothstep(.65, .95, t))
    R, glow = r * 1.12, int(r * 4)
    pad = glow + 2
    x0, y0 = int(x) - pad, int(y) - pad
    if x0 < 0 or y0 < 0 or x0 + 2 * pad > img.shape[1] or y0 + 2 * pad > img.shape[0] or r < 2:
        return
    roi = img[y0:y0 + 2 * pad, x0:x0 + 2 * pad].astype(np.float32)
    yy, xx = np.mgrid[0:2 * pad, 0:2 * pad]
    dist = np.hypot(xx - (x - x0), yy - (y - y0))
    roi += (np.exp(-(dist / (r * 1.5)) ** 2) * show * .55)[..., None] * np.array([10, 0, 190], np.float32)
    k, n = 8, 2 * pad * 8
    cx, cy, RR = (x - x0) * k, (y - y0) * k, R * k
    at = lambda q, d: (int(cx + math.cos(q) * d), int(cy + math.sin(q) * d))
    spin = 9 * t * t
    layers = []
    for kind in (0, 1):
        e = np.zeros((n, n, 3), np.uint8)
        cv2.circle(e, at(0, 0), int(RR), (22, 12, 215), -1)
        for j in range(3):
            a = spin + j * 2 * math.pi / 3
            if kind == 0:
                for s in range(8):
                    cv2.circle(e, at(a + s * .11, RR * .58), max(1, int(RR * .18 * (1 - s / 9))), (0, 0, 0), -1)
            else:
                outer = [at(a + u * 1.5, RR * (.18 + .78 * u)) for u in np.linspace(0, 1, 14)]
                inner = [at(a + .95 + u * .55, RR * (.18 + .78 * u)) for u in np.linspace(1, 0, 14)]
                cv2.fillPoly(e, [np.array(outer + inner, np.int32)], (0, 0, 0))
        cv2.circle(e, at(0, 0), int(RR * .24), (0, 0, 0), -1)
        cv2.circle(e, at(0, 0), int(RR), (0, 0, 0), max(1, int(RR / 7)))
        layers.append(cv2.resize(e, (2 * pad, 2 * pad), interpolation=cv2.INTER_AREA).astype(np.float32))
    cover = np.clip(R - dist + .5, 0, 1)[..., None] * show * .94
    roi += (layers[0] * (1 - morph) + layers[1] * morph - roi) * cover
    img[y0:y0 + 2 * pad, x0:x0 + 2 * pad] = np.clip(roi, 0, 255).astype(np.uint8)


class Sound:
    """Everything is synthesised, so there are no audio files to ship."""
    RATE = 44100

    def __init__(self, muted=False):
        self.muted = muted
        self.vanish, self.back = self._make(False), self._make(True)

    def _make(self, reverse):
        rng, sr = np.random.default_rng(7), self.RATE
        n = int(sr * DURATION / (RETURN_SPEED if reverse else 1))
        t = np.arange(n) / sr
        scale = DURATION / t[-1]
        when = (DURATION - t * scale) if reverse else t          # effect time at each sample
        flock = smoothstep(1.2, 2.4, when) * (1 - smoothstep(3.4, DURATION, when))
        noise = rng.normal(0, 1, n)
        low = np.convolve(noise, np.hanning(90) / 45, "same")
        flaps = sum(np.maximum(0, np.sin(2 * np.pi * f * t + p)) ** 4 for f, p in
                    zip(rng.uniform(8, 13, 7), rng.uniform(0, 6, 7))) / 3
        out = low * flaps * flock * .55 + np.convolve(noise, np.hanning(400) / 200, "same") * flock * .8

        def put(at, x):
            i = int(at * sr)
            m = min(len(x), n - i)
            if m > 0:
                out[i:i + m] += x[:m]

        for at in ((.45, .80) if not reverse else (t[-1] - .7,)):   # deep boom
            q = np.arange(int(.8 * sr)) / sr
            put(at, np.sin(2 * np.pi * (38 * q + 5 * (1 - np.exp(-q * 14)))) * np.exp(-q * 5) * .75)
        if not reverse:                                             # eye shimmer
            q = np.arange(int(.9 * sr)) / sr
            put(.05, sum(np.sin(2 * np.pi * f * q) for f in (2093, 3136, 4710)) * np.exp(-q * 5) * .04)
        lo, hi = (.2, t[-1] * .6) if reverse else (1.3, 3.9)
        for at in rng.uniform(lo, hi, 15):                          # caws
            q = np.arange(int(rng.uniform(.16, .30) * sr)) / sr
            u = q / q[-1]
            f = rng.uniform(430, 620) * (1 + .18 * np.sin(np.pi * u) - .12 * u)
            ph = 2 * np.pi * np.cumsum(f) / sr + 1.1 * np.sin(2 * np.pi * 72 * q)
            caw = np.tanh(3 * sum(np.sin(h * ph) * a for h, a in ((1, .4), (2, .9), (3, 1), (4, .6), (5, .4))))
            put(at, (caw + rng.normal(0, .25, len(q))) * np.sin(np.pi * u) ** .6 * rng.uniform(.04, .15))
        return (np.tanh(out) * .8 * np.minimum(1, np.minimum(t, t[-1] - t) / .03)).astype(np.float32)

    def play(self, clip):
        if self.muted:
            return
        try:
            import sounddevice as sd
            sd.play(clip, self.RATE)
        except Exception as e:
            print("Sound is off:", e)
            self.muted = True


def match_light(plate, frame, mask):
    """Nudge the saved room to the camera's current exposure so the swap is invisible."""
    room = mask[::4, ::4] < .05
    if room.sum() < 500:
        return plate
    gain = (frame[::4, ::4][room].mean(0) + 1) / (plate[::4, ::4][room].mean(0) + 1)
    return np.clip(plate * np.clip(gain, .8, 1.25), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--virtual", action="store_true", help="send to OBS Virtual Camera")
    ap.add_argument("--mute", action="store_true", help="no sound")
    ap.add_argument("--debug", action="store_true", help="print what the hand detector sees")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Can't read the camera. On Mac, allow your terminal app in System Settings > "
                         "Privacy & Security > Camera, then restart it. Or try --camera 1.")
    h, w = frame.shape[:2]

    vcam = None
    if args.virtual:
        import pyvirtualcam
        try:
            vcam = pyvirtualcam.Camera(w, h, 30, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as e:
            raise SystemExit(f"No virtual camera: {e}\nInstall OBS, start and stop its "
                             "virtual camera once, then try again.")
        print("Virtual camera:", vcam.device)

    tracker, seal = Tracker(), HandSeal(args.debug)
    gpu, sound, mask, tick = Renderer(w, h), Sound(args.mute), None, 0
    cv2.namedWindow("Crow vanish", cv2.WINDOW_NORMAL)
    cv2.imshow("Crow vanish", frame)
    cv2.resizeWindow("Crow vanish", 800, 800 * h // w)
    cv2.moveWindow("Crow vanish", 200, 80)
    cv2.setWindowProperty("Crow vanish", cv2.WND_PROP_TOPMOST, 1)      # stay above other windows
    state, started, bg, plates = "background", time.monotonic(), None, []
    print("Step out of the frame for 4 seconds...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped.")
                break
            now = time.monotonic()
            t = now - started
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out, hint = frame, ""
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                state, started, t, plates = "background", now, 0, []

            if key == ord("m"):
                sound.muted = not sound.muted
                print("Muted" if sound.muted else "Sound on")

            if state == "background":
                hint = f"Step out of the frame: {max(0, BACKGROUND_WAIT - t):.0f}"
                if t > BACKGROUND_WAIT - 1:
                    plates.append(frame)
                    plates = plates[-15:]
                if t >= BACKGROUND_WAIT:
                    bg = np.median(np.stack(plates), axis=0).astype(np.uint8)
                    state = "visible"
                    print("Background saved. Come back and make your hand sign.")
            elif state in ("visible", "gone"):
                fired = seal.update(tracker.find_hands(rgb), now)
                if state == "gone":
                    out = bg
                vanish = state == "visible" and (fired or key == ord("v"))
                back = state == "gone" and (fired or key == ord("r"))
                if vanish or back:
                    mask = tracker.find_mask(rgb)
                    if vanish:
                        bg = match_light(bg, frame, mask)
                    gpu.begin(mask, bg)
                    sound.play(sound.vanish if vanish else sound.back)
                    state, started = "vanishing" if vanish else "returning", now
            else:
                tick += 1
                if tick % 3 == 0:
                    seal.update(tracker.find_hands(rgb), now)  # notice hands separating
                tt = t if state == "vanishing" else DURATION - t * RETURN_SPEED
                if tt >= DURATION or tt <= 0:
                    state = "gone" if state == "vanishing" else "visible"
                    out = bg if state == "gone" else frame
                else:
                    if tt < DISSOLVE_END + .3:
                        mask = mask * .35 + tracker.find_mask(rgb) * .65
                    lit = frame.copy()
                    if tt < DISSOLVE_START + 1:
                        for x, y, r in tracker.find_eyes(rgb):
                            draw_eye(lit, x, y, r, tt)
                    out = gpu.render(lit, mask, tt, state == "vanishing")

            if vcam:
                vcam.send(out)
            view = out.copy() if args.no_mirror else cv2.flip(out, 1)
            if hint:
                cv2.putText(view, hint, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(view, hint, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Crow vanish", view)
    finally:
        cap.release()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

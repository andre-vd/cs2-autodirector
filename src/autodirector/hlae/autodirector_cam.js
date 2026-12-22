"use strict";
// autodirector camera for HLAE (AfxHookSource2 mirv-script).
// Load in CS2 (launched via HLAE):  mirv_script_load "<full path>\autodirector_cam.js"
//
// Console commands (sent by the Python director over netcon):
//   ad_cam cut x y z pitch yaw [fov]   instant hard cut to this pose (camera override on)
//   ad_cam look x y z                  keep the camera where it is, smoothly aim at this point
//   ad_cam lookrate r                  aiming smoothness: fraction of the remaining turn per second (default 6)
//   ad_cam move x y z seconds          eased move (dolly / crane) of the camera position
//   ad_cam fov f                       field of view while overriding
//   ad_cam path t0 x y z t1 x y z ...  camera position keyframes (seconds from now, demo time), smooth
//   ad_cam nade x y z                  find the grenade projectile spawning near (x,y,z) and keep it framed
//                                      every frame (true position, bounces included)
//   ad_cam track name1,name2,...       keep these players framed (per-frame positions), auto zoom
//   ad_cam autofov 0|1                 zoom to fit tracked players / grenade (default 1)
//   ad_cam ridepath t x y z ...        predicted arc (fallback if the projectile can't be found)
//   ad_cam ride x y z                  RIDE the grenade released near (x,y,z): camera on its trail just
//                                      behind it looking where it flies, holds back on the landing (bloom)
//   ad_cam lockon x y z                aim locked on a point with a smooth spring (use with move: parallax dolly)
//   ad_cam operator n1,n2 dz vmax      static camera operator: holds still while the players stay within a
//                                      dead zone of dz degrees, eases a pan (<= vmax deg/s) when they drift out
//   ad_cam off                         stop overriding: CS2's own spectator camera again
//   ad_cam status                      print the current state
{
    const id = 'autodirector_cam/5f0b7c7e-1d1a-4b55-9d6c-ad0000000001';
    if (globalThis[id] !== undefined) {
        globalThis[id].unregister();
        mirv.events.cViewRenderSetupView.off(id);
        delete globalThis[id];
    }

    const st = {
        active: false,
        pos: [0, 0, 0], pitch: 0, yaw: 0, fov: 90,
        look: null,                 // [x,y,z] aim target or null
        lookRate: 6.0,
        moveFrom: null, moveTo: null, moveT0: 0, moveDur: 0,
        lastMs: 0,
        path: null, pathT0: 0,      // [[t, x, y, z], ...] relative seconds
        nadeAt: null, nadeIdx: -1, nadeT0: 0,
        track: [], trackIdx: [], trackT: 0,
        ride: false, rideAt: null, rideIdx: -1, rideT0: 0, trail: [], ridePath: null, landed: null, slowSince: -1,
        autoFov: true, fovWant: 90,
        aimMode: 'exp', vYaw: 0, vPitch: 0, dz: 9, vmax: 35, engY: false, engP: false, lockPt: null,
    };
    const tnow = () => { const d = mirv.isPlayingDemo() ? mirv.getDemoTime() : undefined; return (d === undefined || d === null) ? Date.now() / 1000 : d; };

    const findProjectile = () => {
        let best = -1, bestD = 260;
        const hi = mirv.getHighestEntityIndex();
        for (let i = 1; i <= hi; i++) {
            const e = mirv.getEntityFromIndex(i);
            if (e === null) continue;
            const cn = e.getClassName();
            if (!cn || cn.indexOf('rojectile') < 0) continue;
            const o = e.getOrigin();
            const d = Math.hypot(o[0] - st.nadeAt[0], o[1] - st.nadeAt[1], o[2] - st.nadeAt[2]);
            if (d < bestD) { bestD = d; best = i; }
        }
        return best;
    };
    const resolveTrack = () => {
        st.trackIdx = [];
        for (let i = 1; i <= 64; i++) {
            const c = mirv.getEntityFromIndex(i);
            if (c === null || !c.isPlayerController()) continue;
            const nm = c.getSanitizedPlayerName();
            if (nm !== null && st.track.indexOf(nm) >= 0) {
                const h = c.getPlayerPawnHandle();
                if (mirv.isHandleValid(h)) st.trackIdx.push(mirv.getHandleEntryIndex(h));
            }
        }
    };
    const trackedPoints = () => {
        const pts = [];
        for (const i of st.trackIdx) {
            const e = mirv.getEntityFromIndex(i);
            if (e !== null && e.getHealth() > 0) { const o = e.getOrigin(); pts.push([o[0], o[1], o[2] + 40]); }
        }
        return pts;
    };
    const fitFov = (pts) => {
        // horizontal half-angle needed to keep all points in frame, + margin; 16:9 vertical slack
        let m = 0;
        for (const p of pts) {
            const a = aimAt(st.pos, p);
            m = Math.max(m, Math.abs(wrap(a[1] - st.yaw)), Math.abs(a[0] - st.pitch) * 1.78);
        }
        return Math.max(35, Math.min(90, 2 * m + 22));
    };
    const lerp3 = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
    const trailAt = (back) => {
        // point on the trail `back` seconds before the newest sample (interpolated)
        const T = st.trail;
        const tq = T[T.length - 1][0] - back;
        for (let i = T.length - 1; i > 0; i--) {
            if (T[i - 1][0] <= tq) {
                const u = (tq - T[i - 1][0]) / Math.max(1e-6, T[i][0] - T[i - 1][0]);
                return lerp3(T[i - 1][1], T[i][1], u);
            }
        }
        return T[0][1];
    };
    const ridePathAt = (tau) => {
        const P = st.ridePath;
        if (tau <= P[0][0]) return [P[0][1], P[0][2], P[0][3]];
        for (let i = 1; i < P.length; i++) {
            if (tau <= P[i][0]) {
                const u = (tau - P[i - 1][0]) / Math.max(1e-6, P[i][0] - P[i - 1][0]);
                return lerp3([P[i - 1][1], P[i - 1][2], P[i - 1][3]], [P[i][1], P[i][2], P[i][3]], u);
            }
        }
        const L = P[P.length - 1];
        return [L[1], L[2], L[3]];
    };
    const rideStep = () => {
        const t = tnow();
        if (st.rideIdx < 0 && t - st.rideT0 < 0.6) {
            st.nadeAt = st.rideAt;                 // findProjectile searches near st.nadeAt
            st.rideIdx = findProjectile();
            st.nadeAt = null;
        }
        const e = st.rideIdx >= 0 ? mirv.getEntityFromIndex(st.rideIdx) : null;
        let o = null;
        if (e !== null) { const g = e.getOrigin(); o = [g[0], g[1], g[2]]; }
        else if (st.rideIdx < 0 && st.ridePath !== null && st.landed === null) o = ridePathAt(t - st.rideT0);
        if (o !== null && st.landed === null) {
            const last = st.trail.length ? st.trail[st.trail.length - 1] : null;
            if (!last || t > last[0]) st.trail.push([t, o]);
            while (st.trail.length > 2 && t - st.trail[0][0] > 1.5) st.trail.shift();
            // speed over the last ~0.1 s
            const back = trailAt(0.1), d = Math.hypot(o[0] - back[0], o[1] - back[1], o[2] - back[2]);
            const moving = d > 4;
            if (!moving && t - st.rideT0 > 0.3) {
                if (st.slowSince < 0) st.slowSince = t;
                if (t - st.slowSince > 0.15) st.landed = o;
            } else st.slowSince = -1;
            if (st.landed === null) {
                const cam = trailAt(0.07);
                st.pos = [cam[0], cam[1], cam[2] + 6];
                const ahead = [o[0] + (o[0] - back[0]) * 1.5, o[1] + (o[1] - back[1]) * 1.5, o[2] + (o[2] - back[2]) * 1.5];
                st.look = ahead;
            }
        } else if (o === null && st.landed === null && st.trail.length) {
            st.landed = st.trail[st.trail.length - 1][1];          // projectile gone: molotov / HE / flash popped
        }
        if (st.landed !== null) {
            // hold a little way back along the flight path (air the grenade flew through), watch the bloom
            if (!st.holdPos) { const hp = st.trail.length > 1 ? trailAt(0.22) : st.pos; st.holdPos = [hp[0], hp[1], hp[2] + 20]; }
            st.pos = st.holdPos;
            st.look = st.landed;
        }
    };
    const pathPos = (tau) => {
        const P = st.path;
        if (tau <= P[0][0]) return [P[0][1], P[0][2], P[0][3]];
        for (let i = 1; i < P.length; i++) {
            if (tau <= P[i][0]) {
                const u = ease((tau - P[i - 1][0]) / Math.max(1e-6, P[i][0] - P[i - 1][0]));
                // smoothstep per segment + Catmull-Rom tangents would be nicer; this is C1 at keys via ease
                return [0, 1, 2].map((k) => P[i - 1][k + 1] + (P[i][k + 1] - P[i - 1][k + 1]) * u);
            }
        }
        const L = P[P.length - 1];
        return [L[1], L[2], L[3]];
    };

    const now = () => Date.now();
    const wrap = (a) => { while (a > 180) a -= 360; while (a < -180) a += 360; return a; };
    const ease = (u) => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
    const aimAt = (p, t) => {
        const dx = t[0] - p[0], dy = t[1] - p[1], dz = t[2] - p[2];
        const yaw = Math.atan2(dy, dx) * 180 / Math.PI;
        const pitch = -Math.atan2(dz, Math.sqrt(dx * dx + dy * dy)) * 180 / Math.PI;   // Source: + = down
        return [pitch, yaw];
    };

    // critically damped spring with a speed cap: smooth start and stop, no lurch
    const springStep = (x, v, target, w, dt, vmax) => {
        const acc = w * w * (target - x) - 2 * w * v;
        v = Math.max(-vmax, Math.min(vmax, v + acc * dt));
        return [x + v * dt, v];
    };
    const aimStep = (dt) => {
        if (dt <= 0) return;
        let want = null;
        if (st.aimMode === 'lockon' && st.lockPt) want = aimAt(st.pos, st.lockPt);
        if (st.aimMode === 'operator') {
            if (tnow() - st.trackT > 1.0) { resolveTrack(); st.trackT = tnow(); }
            const pts = trackedPoints();
            if (pts.length) {
                const c = [0, 0, 0];
                for (const q of pts) for (let k = 0; k < 3; k++) c[k] += q[k] / pts.length;
                want = aimAt(st.pos, c);
            }
        }
        let tY = st.yaw, tP = st.pitch;
        if (want !== null) {
            const eY = wrap(want[1] - st.yaw), eP = want[0] - st.pitch;
            if (st.aimMode === 'operator') {
                // engage when the subjects leave the dead zone, settle once they are well inside it again
                if (Math.abs(eY) > st.dz) st.engY = true; else if (Math.abs(eY) < st.dz * 0.25) st.engY = false;
                if (Math.abs(eP) > st.dz * 0.6) st.engP = true; else if (Math.abs(eP) < st.dz * 0.15) st.engP = false;
                if (st.engY) tY = st.yaw + eY;
                if (st.engP) tP = st.pitch + eP;
            } else { tY = st.yaw + eY; tP = st.pitch + eP; }
        }
        const w = st.aimMode === 'operator' ? 2.2 : 1.6;
        let r = springStep(st.yaw, st.vYaw, tY, w, dt, st.vmax); st.yaw = wrap(r[0]); st.vYaw = r[1];
        r = springStep(st.pitch, st.vPitch, tP, w, dt, st.vmax * 0.6); st.pitch = r[0]; st.vPitch = r[1];
    };

    const onView = (e) => {
        if (!st.active) return;
        const t = now();
        const dt = st.lastMs ? Math.min(0.1, (t - st.lastMs) / 1000) : 0;
        st.lastMs = t;
        if (st.moveTo !== null) {
            const u = st.moveDur > 0 ? (t - st.moveT0) / (st.moveDur * 1000) : 1;  // wall clock (eased push-in)
            const k = ease(u);
            for (let i = 0; i < 3; i++) st.pos[i] = st.moveFrom[i] + (st.moveTo[i] - st.moveFrom[i]) * k;
            if (u >= 1) st.moveTo = null;
        }
        if (st.path !== null) st.pos = pathPos(tnow() - st.pathT0);
        if (st.ride) rideStep();
        if (st.nadeAt !== null) {
            if (st.nadeIdx < 0 && tnow() - st.nadeT0 < 0.6) st.nadeIdx = findProjectile();
            const e = st.nadeIdx >= 0 ? mirv.getEntityFromIndex(st.nadeIdx) : null;
            if (e !== null) { const o = e.getOrigin(); st.look = [o[0], o[1], o[2]]; }
        }
        if (st.track.length) {
            if (tnow() - st.trackT > 1.0) { resolveTrack(); st.trackT = tnow(); }
            const pts = trackedPoints();
            if (pts.length) {
                const c = [0, 0, 0];
                for (const p of pts) for (let k = 0; k < 3; k++) c[k] += p[k] / pts.length;
                st.look = c;
                if (st.autoFov) st.fovWant = fitFov(pts);
            }
        }
        if (st.autoFov && dt > 0) st.fov += (st.fovWant - st.fov) * (1 - Math.exp(-1.5 * dt));
        if (st.aimMode === 'lockon' || st.aimMode === 'operator') {
            aimStep(dt);
        } else if (st.look !== null) {
            const want = aimAt(st.pos, st.look);
            const a = dt > 0 ? 1 - Math.exp(-st.lookRate * dt) : 0;
            st.pitch += (want[0] - st.pitch) * a;
            st.yaw = wrap(st.yaw + wrap(want[1] - st.yaw) * a);
        }
        return { x: st.pos[0], y: st.pos[1], z: st.pos[2], rX: st.pitch, rY: st.yaw, rZ: 0, fov: st.fov };
    };

    const enable = () => {
        if (!st.active) {
            mirv.events.cViewRenderSetupView.on(id, onView);
            st.active = true;
        }
    };

    const fn = (args) => {
        const n = args.argC();
        const a = (i) => args.argV(i);
        const f = (i) => parseFloat(args.argV(i));
        const cmd = n >= 2 ? a(1).toLowerCase() : '';
        if (cmd === 'cut' && n >= 7) {
            st.pos = [f(2), f(3), f(4)]; st.pitch = f(5); st.yaw = f(6);
            if (n >= 8) st.fov = f(7);
            st.look = null; st.moveTo = null; st.lastMs = 0;
            st.path = null; st.nadeAt = null; st.nadeIdx = -1; st.track = []; st.trackIdx = [];
            st.ride = false; st.trail = []; st.landed = null; st.holdPos = null;
            st.ride = false; st.trail = []; st.landed = null; st.holdPos = null; st.ridePath = null;
            st.aimMode = 'exp'; st.vYaw = 0; st.vPitch = 0; st.engY = false; st.engP = false; st.lockPt = null;
            st.fovWant = st.fov;
            enable();
            return;
        }
        if (cmd === 'lockon' && n >= 5) { st.aimMode = 'lockon'; st.lockPt = [f(2), f(3), f(4)]; st.autoFov = false; st.fovWant = st.fov; return; }
        if (cmd === 'operator' && n >= 3) {
            st.aimMode = 'operator'; st.track = a(2).split(','); st.trackT = -1e9; st.autoFov = false; st.fovWant = st.fov;
            if (n >= 4) st.dz = f(3);
            if (n >= 5) st.vmax = f(4);
            return;
        }
        if (cmd === 'ridepath' && n >= 6 && (n - 2) % 4 === 0) {
            const P = [];
            for (let i = 2; i + 3 < n; i += 4) P.push([f(i), f(i + 1), f(i + 2), f(i + 3)]);
            st.ridePath = P;
            return;
        }
        if (cmd === 'ride' && n >= 5) {
            st.ride = true; st.rideAt = [f(2), f(3), f(4)]; st.rideIdx = -1; st.rideT0 = tnow();
            st.trail = []; st.landed = null; st.holdPos = null; st.slowSince = -1; st.nadeAt = null; st.nadeIdx = -1;
            st.lookRate = 14; st.autoFov = false;
            return;
        }
        if (cmd === 'path' && n >= 6 && (n - 2) % 4 === 0) {
            const P = [];
            for (let i = 2; i + 3 < n; i += 4) P.push([f(i), f(i + 1), f(i + 2), f(i + 3)]);
            st.path = P; st.pathT0 = tnow(); st.moveTo = null;
            return;
        }
        if (cmd === 'nade' && n >= 5) { st.nadeAt = [f(2), f(3), f(4)]; st.nadeIdx = -1; st.nadeT0 = tnow(); return; }
        if (cmd === 'track' && n >= 3) { st.track = a(2).split(','); st.trackT = -1e9; return; }
        if (cmd === 'autofov' && n >= 3) { st.autoFov = f(2) > 0; if (!st.autoFov) st.fovWant = st.fov; return; }
        if (cmd === 'look' && n >= 5) { st.look = [f(2), f(3), f(4)]; return; }
        if (cmd === 'lookrate' && n >= 3) { st.lookRate = f(2); return; }
        if (cmd === 'fov' && n >= 3) { st.fov = f(2); return; }
        if (cmd === 'move' && n >= 6) {
            st.moveFrom = [st.pos[0], st.pos[1], st.pos[2]];
            st.moveTo = [f(2), f(3), f(4)];
            st.moveDur = f(5); st.moveT0 = now();
            return;
        }
        if (cmd === 'off') {
            mirv.events.cViewRenderSetupView.off(id);
            st.active = false; st.look = null; st.moveTo = null;
            st.path = null; st.nadeAt = null; st.nadeIdx = -1; st.track = []; st.trackIdx = [];
            st.ride = false; st.trail = []; st.landed = null; st.holdPos = null;
            return;
        }
        if (cmd === 'status') {
            mirv.message('ad_cam nadeIdx=' + st.nadeIdx + ' tracked=' + st.trackIdx.length + ' path=' + (st.path ? st.path.length : 0) + ' ');
            mirv.message('ad_cam active=' + st.active + ' pos=' + st.pos.map((v) => v.toFixed(1)).join(',') +
                ' pitch=' + st.pitch.toFixed(1) + ' yaw=' + st.yaw.toFixed(1) + ' fov=' + st.fov +
                ' look=' + (st.look ? st.look.map((v) => v.toFixed(0)).join(',') : 'none') + '\n');
            return;
        }
        mirv.message('ad_cam cut x y z pitch yaw [fov] | look x y z | lookrate r | move x y z s | fov f | off | status\n');
    };

    const command = new AdvancedfxConCommand(fn);
    globalThis[id] = command;
    command.register('ad_cam', 'autodirector camera override');
    mirv.message('autodirector_cam loaded: ad_cam\n');
}

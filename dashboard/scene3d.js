// 3D scenes for the dashboard and the training screen. Both draw real values from the run:
//   town3D:    one house per test meter, height = risk score, colour = what happened at the visit
//   network3D: one line per weight of the neural network, updated while it trains
// Uses three.js (three.bundle.js, MIT licence). Each function returns null if the browser has no WebGL.
const Scene3D = (() => {
  const T = THREE, STILL = matchMedia("(prefers-reduced-motion: reduce)").matches;

  function stage(host, {fov, pos, target, fog, spin}) {
    let renderer;
    try { renderer = new T.WebGLRenderer({antialias: true, alpha: true}); } catch { return null; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    host.append(renderer.domElement);
    const scene = new T.Scene(), cam = new T.PerspectiveCamera(fov, 2, .1, 200);
    if (fog) scene.fog = new T.Fog(...fog);
    cam.position.set(...pos);
    const ctl = new T.OrbitControls(cam, renderer.domElement);
    ctl.target.set(...target); ctl.enableZoom = false; ctl.enablePan = false; ctl.enableDamping = true;
    ctl.maxPolarAngle = 1.45; ctl.minPolarAngle = .5; ctl.autoRotate = !STILL; ctl.autoRotateSpeed = spin;
    renderer.domElement.style.touchAction = "pan-y";          // a finger can still scroll the page
    const base = cam.position.clone().sub(ctl.target);
    const size = () => { const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return; renderer.setSize(w, h); cam.aspect = w / h;
      const far = Math.max(1, 1.75 / cam.aspect), dir = cam.position.clone().sub(ctl.target).normalize();
      cam.position.copy(ctl.target).addScaledVector(dir, base.length() * far); cam.updateProjectionMatrix(); };
    new ResizeObserver(size).observe(host); size();
    let vis = true, last = 0; const ticks = [];
    new IntersectionObserver(e => vis = e[0].isIntersecting).observe(host);
    const loop = now => { requestAnimationFrame(loop); if (!vis || document.hidden) return;
      const dt = Math.min(.05, (now - last) / 1000); last = now; ticks.forEach(f => f(dt, now / 1000)); ctl.update(); renderer.render(scene, cam); };
    requestAnimationFrame(loop);
    return {scene, cam, ctl, el: renderer.domElement, tick: f => ticks.push(f)};
  }
  function label(text, color = "#cfdcd3", h = .9) {
    const c = document.createElement("canvas"), g = c.getContext("2d"), font = "600 44px 'IBM Plex Mono',monospace";
    g.font = font; c.width = Math.ceil(g.measureText(text).width) + 12; c.height = 60; g.font = font; g.fillStyle = color; g.fillText(text, 6, 44);
    const s = new T.Sprite(new T.SpriteMaterial({map: new T.CanvasTexture(c), transparent: true, depthTest: false})); s.scale.set(h * c.width / 60, h, 1); return s;
  }

  // ------------------------------------------------------------------ the town
  const LOOK = {tn: ["#3fb39c", "#247565"], tp: ["#ff5c93", "#c2185b"], fp: ["#f2a900", "#a87400"], fn: ["#8a9a91", "#ff5c93"], idle: ["#4c7463", "#2f5646"]};
  const TEXT = {tn: "left alone, honest", tp: "visited, theft confirmed", fp: "visited, meter OK", fn: "not flagged, theft missed"};
  function town3D(host, n = 200, cols = 20) {
    const st = stage(host, {fov: 38, pos: [12.6, 11, 19], target: [0, .5, 0], fog: ["#123a2b", 26, 58], spin: .45});
    if (!st) return null;
    const {scene, cam} = st, rows = Math.ceil(n / cols), m = new T.Matrix4(), col = new T.Color();
    scene.add(new T.HemisphereLight("#dff5e8", "#2c5a44", 2.6)); const sun = new T.DirectionalLight("#fff1cf", 3); sun.position.set(-8, 14, 9); scene.add(sun);
    const ground = new T.Mesh(new T.PlaneGeometry(400, 400), new T.MeshLambertMaterial({color: "#174a35"})); ground.rotation.x = -Math.PI / 2; scene.add(ground);
    const X = c => (c - (cols - 1) / 2) * 1.12 + (Math.floor(c / 5) - 1.5) * .9, Z = r => (r - (rows - 1) / 2) * 1.2 + (Math.floor(r / 2) - 2) * .8;
    const at = i => [X(i % cols), Z(Math.floor(i / cols))];
    const box = new T.BoxGeometry(.78, 1, .78).translate(0, .5, 0), roof = new T.ConeGeometry(.68, .5, 4).rotateY(Math.PI / 4).translate(0, .25, 0);
    const beam = new T.CylinderGeometry(.1, .3, 1, 10, 1, true).translate(0, .5, 0);
    const lam = () => new T.MeshLambertMaterial();
    const B = new T.InstancedMesh(box, lam(), n), R = new T.InstancedMesh(roof, lam(), n);
    const L = new T.InstancedMesh(beam, new T.MeshBasicMaterial({transparent: true, opacity: .34, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide}), n);
    B.frustumCulled = R.frustumCulled = L.frustumCulled = false; scene.add(B, R, L);
    const H = Array.from({length: n}, () => ({h: .45, to: .45, beam: 0, cls: "idle", p: null, k: null}));
    const paint = i => { const [b, r] = LOOK[H[i].cls]; B.setColorAt(i, col.set(b)); R.setColorAt(i, col.set(r)); L.setColorAt(i, col.set(b)); B.instanceColor.needsUpdate = R.instanceColor.needsUpdate = L.instanceColor.needsUpdate = true; };
    const place = i => { const [x, z] = at(i), h = H[i]; B.setMatrixAt(i, m.makeScale(1, h.h, 1).setPosition(x, 0, z)); R.setMatrixAt(i, m.makeTranslation(x, h.h, z)); L.setMatrixAt(i, m.makeScale(1, Math.max(h.beam, .0001), 1).setPosition(x, h.h + .2, z)); };
    H.forEach((_, i) => { paint(i); place(i); });
    // poles, wires and the current running along the streets between the rows
    const wires = [], paths = [], pole = new T.CylinderGeometry(.05, .07, 2.6, 6).translate(0, 1.3, 0), pm = new T.MeshLambertMaterial({color: "#8a7a58"});
    for (let r = 1; r < rows - 1; r += 2) { const z = (Z(r) + Z(r + 1)) / 2, xs = [0, 5, 10, 15].map(c => X(c) - 1).concat(X(cols - 1) + 1);
      xs.forEach(x => { const o = new T.Mesh(pole, pm); o.position.set(x, 0, z); scene.add(o); });
      const pts = []; for (let k = 0; k < xs.length - 1; k++) for (let s = 0; s <= 12; s++) { const t = s / 12; pts.push([xs[k] + (xs[k + 1] - xs[k]) * t, 2.5 - 1.6 * t * (1 - t), z]); }
      paths.push(pts); for (let k = 1; k < pts.length; k++) wires.push(...pts[k - 1], ...pts[k]); }
    scene.add(new T.LineSegments(new T.BufferGeometry().setAttribute("position", new T.Float32BufferAttribute(wires, 3)), new T.LineBasicMaterial({color: "#6f8a7b"})));
    const per = 7, spark = new T.BufferGeometry().setAttribute("position", new T.Float32BufferAttribute(new Float32Array(paths.length * per * 3), 3));
    const sparks = new T.Points(spark, new T.PointsMaterial({color: "#f2a900", size: .3, transparent: true, blending: T.AdditiveBlending, depthWrite: false})); sparks.frustumCulled = false; scene.add(sparks);
    const ring = new T.Mesh(new T.RingGeometry(.62, .78, 28), new T.MeshBasicMaterial({color: "#f2a900", side: T.DoubleSide})); ring.rotation.x = -Math.PI / 2; ring.visible = false; scene.add(ring);
    st.tick((dt, now) => {
      let moved = false; const k = STILL ? 1 : 1 - Math.exp(-dt * 9);
      H.forEach((h, i) => { const bt = h.cls === "tp" ? 3 : h.cls === "fp" ? 1.4 : 0; if (Math.abs(h.to - h.h) + Math.abs(bt - h.beam) > .002) { h.h += (h.to - h.h) * k; h.beam += (bt - h.beam) * k; place(i); moved = true; } });
      if (moved) B.instanceMatrix.needsUpdate = R.instanceMatrix.needsUpdate = L.instanceMatrix.needsUpdate = true;
      const a = spark.attributes.position; paths.forEach((p, j) => { for (let s = 0; s < per; s++) { const u = ((s / per + (STILL ? 0 : now * .05) + j * .07) % 1) * (p.length - 1), q = Math.floor(u), f = u - q, A = p[q], C = p[Math.min(q + 1, p.length - 1)]; a.setXYZ(j * per + s, A[0] + (C[0] - A[0]) * f, A[1] + (C[1] - A[1]) * f, A[2]); } }); a.needsUpdate = true;
    });
    // point at a house to read its meter
    const tip = document.createElement("div"); tip.className = "tip3d"; tip.hidden = true; host.append(tip);
    const ray = new T.Raycaster(), v = new T.Vector2();
    st.el.addEventListener("pointermove", e => { const b = st.el.getBoundingClientRect(); v.set((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2); ray.setFromCamera(v, cam); B.boundingSphere = null;
      const hit = ray.intersectObject(B)[0], h = hit && H[hit.instanceId]; tip.hidden = !h || h.p === null; if (tip.hidden) return;
      tip.textContent = `Meter #${String(h.k + 1).padStart(4, "0")} · risk ${h.p.toFixed(2)} · ${TEXT[h.cls]}`; tip.style.left = Math.max(4, Math.min(e.clientX - b.left + 14, b.width - tip.offsetWidth - 6)) + "px"; tip.style.top = Math.max(6, e.clientY - b.top - 38) + "px"; });
    st.el.addEventListener("pointerleave", () => tip.hidden = true);
    return {set(i, cls, p, k) { Object.assign(H[i], {cls, p, k, to: .45 + 3 * p}); paint(i); const [x, z] = at(i); ring.position.set(x, .03, z); ring.visible = true; },
            clear() { H.forEach((h, i) => { Object.assign(h, {cls: "idle", p: null, to: .45}); paint(i); }); ring.visible = false; }};
  }

  // ------------------------------------------------------------------ the neural network
  function network3D(host, sizes) {
    const st = stage(host, {fov: 40, pos: [4, 3.2, 13.5], target: [0, .2, 0], spin: .7});
    if (!st) return null;
    st.scene.background = new T.Color("#0a2217");
    const {scene} = st, gap = 15 / (sizes.length - 1), layers = sizes.map((n, l) => { const c = Math.ceil(Math.sqrt(n)), r = Math.ceil(n / c);
      return Array.from({length: n}, (_, i) => [l * gap - 7.5, ((r - 1) / 2 - Math.floor(i / c)) * .82, (i % c - (c - 1) / 2) * .82]); });
    const pos = []; for (let l = 0; l < sizes.length - 1; l++) for (const a of layers[l]) for (const b of layers[l + 1]) pos.push(...a, ...b);     // same order as Keras weights: input, then unit
    const g = new T.BufferGeometry(); g.setAttribute("position", new T.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new T.Float32BufferAttribute(new Float32Array(pos.length), 3));
    scene.add(new T.LineSegments(g, new T.LineBasicMaterial({vertexColors: true, transparent: true, blending: T.AdditiveBlending, depthWrite: false})));
    const all = layers.flat(), N = new T.InstancedMesh(new T.SphereGeometry(.15, 14, 10), new T.MeshBasicMaterial(), all.length), m = new T.Matrix4(), col = new T.Color();
    all.forEach((p, i) => { N.setMatrixAt(i, m.makeTranslation(...p)); N.setColorAt(i, col.set("#33584a")); }); scene.add(N);
    [sizes[0] + " features", ...sizes.slice(1, -1).map(n => n + " neurons"), "risk"].forEach((t, l) => { const s = label(t, l === sizes.length - 1 ? "#f2a900" : undefined, .75); s.position.set(l * gap - 7.5, Math.max(...layers[l].map(p => p[1])) + 1, 0); scene.add(s); });
    const c = g.attributes.color; let target = new Float32Array(c.array.length);
    st.tick(dt => { let d = 0; const k = STILL ? 1 : 1 - Math.exp(-dt * 6), a = c.array; for (let i = 0; i < a.length; i++) { const e = target[i] - a[i]; d = Math.max(d, Math.abs(e)); a[i] += e * k; } if (d > .002) c.needsUpdate = true; });
    const off = sizes.map((_, l) => sizes.slice(0, l).reduce((a, b) => a + b, 0));
    // code: one character per weight, 0-9 = positive, a-j = negative, larger = stronger within its layer
    return {weights(code) { const sum = new Float32Array(all.length); let e = 0;
      for (let l = 0; l < sizes.length - 1; l++) for (let i = 0; i < sizes[l]; i++) for (let j = 0; j < sizes[l + 1]; j++, e++) {
        const q = code.charCodeAt(e), neg = q > 90, w = (neg ? q - 97 : q - 48) / 9, s = l === sizes.length - 2 ? w * w : w ** 6 * .5, rgb = neg ? [1, .36, .58] : [.31, .82, .77];
        for (let v = 0; v < 2; v++) for (let k = 0; k < 3; k++) target[e * 6 + v * 3 + k] = rgb[k] * s;
        sum[off[l] + i] += w; }
      sizes.slice(0, -1).forEach((n, l) => { const part = sum.subarray(off[l], off[l] + n), hi = Math.max(...part) || 1; part.forEach((s, i) => N.setColorAt(off[l] + i, col.set("#1f4532").lerp(new T.Color("#f2a900"), (s / hi) ** 3))); });
      N.setColorAt(all.length - 1, col.set("#f2a900")); N.instanceColor.needsUpdate = true; }};
  }
  return {town3D, network3D};
})();

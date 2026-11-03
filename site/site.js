/* Progressive enhancement for the CUDA Compatibility site.
   Every element below is complete HTML without this file: the script adds behaviour, never content.
   Each interactive element declares its interaction contract (contracts/site/*.icp.json) and keeps
   the outcome classes that contract names. No network, no storage except the consent receipt. */
(function () {
  "use strict";
  document.documentElement.classList.remove("no-js");
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* copy-command: outcomes copied | failed | unavailable; recovery is an action (select the text), not a sentence. */
  class CopyCommand extends HTMLElement {
    connectedCallback() {
      var code = this.querySelector("code");
      var button = this.querySelector("button.copy");
      if (!code || !button || this.dataset.ready) return;
      this.dataset.ready = "1";
      this.dataset.contract = "icp:cuda-compatibility/site/copy-command";
      var self = this;
      var label = button.textContent;
      var timer = 0;
      var settle = function (outcome) {
        button.classList.remove("done", "fail");
        self.dataset.outcome = outcome;
        if (outcome === "copied") {
          button.classList.add("done");
          button.textContent = "Copied";
          clearTimeout(timer);
          timer = setTimeout(function () { button.classList.remove("done"); button.textContent = label; delete self.dataset.outcome; }, 1800);
          return;
        }
        button.classList.add("fail");
        button.textContent = "Copy failed";
        if (!self.querySelector(".recover")) {
          var row = document.createElement("div");
          row.className = "recover";
          row.setAttribute("role", "status");
          row.textContent = outcome === "unavailable" ? "Clipboard unavailable in this browser. " : "Clipboard access was denied. ";
          var select = document.createElement("button");
          select.type = "button";
          select.className = "sel";
          select.textContent = "Select command";
          select.addEventListener("click", function () {
            var range = document.createRange();
            range.selectNodeContents(code);
            var selection = window.getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
          });
          row.appendChild(select);
          self.appendChild(row);
        }
      };
      button.addEventListener("click", function () {
        if (!(navigator.clipboard && navigator.clipboard.writeText)) { settle("unavailable"); return; }
        navigator.clipboard.writeText(code.textContent).then(function () { settle("copied"); }, function () { settle("failed"); });
      });
    }
  }
  customElements.define("copy-command", CopyCommand);

  /* consent-choice: a persistent, local mutation. Every explicit choice leaves a receipt (before, after, time,
     policy); dismissal is no change and no receipt; withdrawal writes a new receipt and never deletes the old one.
     analytics.js owns the Google tag and the stored choice; this element only renders the receipt and the actions. */
  var RECEIPTS = "cuda-compat-analytics-receipts";
  var CHOICE = "cuda-compat-analytics-consent";
  function readReceipts() { try { return JSON.parse(localStorage.getItem(RECEIPTS) || "[]"); } catch (e) { return []; } }
  function writeReceipt(after) {
    try {
      var list = readReceipts();
      var before = list.length ? list[list.length - 1].after : "none";
      list.push({ interaction: "consent-choice", before: before, after: after, at: new Date().toISOString(), policy: document.documentElement.dataset.policy || "" });
      localStorage.setItem(RECEIPTS, JSON.stringify(list));
      return list[list.length - 1];
    } catch (e) { return null; }
  }
  class ConsentChoice extends HTMLElement {
    connectedCallback() {
      if (this.dataset.ready) return;
      this.dataset.ready = "1";
      this.dataset.contract = "icp:cuda-compatibility/site/consent-choice";
      var self = this;
      var out = this.querySelector("[data-receipt]");
      var render = function () {
        if (!out) return;
        var list = readReceipts();
        var last = list[list.length - 1];
        var stored = "";
        try { stored = localStorage.getItem(CHOICE) || ""; } catch (e) { stored = ""; }
        out.textContent = "";
        if (!last) {
          out.insertAdjacentHTML("beforeend", '<p class="small mute" role="status">No choice recorded in this browser. Nothing is sent until you allow it.</p>');
          return;
        }
        var map = [["Receipt", "consent-choice, recorded locally, nothing sent"], ["Before", last.before], ["After", last.after], ["Recorded", last.at], ["Policy", last.policy || "privacy sheet"], ["Stored choice", stored || "none"], ["Receipts kept", String(list.length)]];
        var box = document.createElement("div");
        box.className = "receipt";
        box.setAttribute("role", "status");
        map.forEach(function (pair) {
          var b = document.createElement("b"); b.textContent = pair[0];
          var s = document.createElement("span"); s.textContent = pair[1];
          box.appendChild(b); box.appendChild(s);
        });
        out.appendChild(box);
      };
      document.addEventListener("analytics-consent", function (event) {
        var after = event.detail && event.detail.choice === "accepted" ? "allowed" : "not allowed";
        writeReceipt(after);
        render();
      });
      this.querySelectorAll("[data-analytics-choice]").forEach(function (button) {
        button.addEventListener("click", function () { self.dataset.outcome = button.dataset.analyticsChoice; });
      });
      render();
    }
  }
  customElements.define("consent-choice", ConsentChoice);

  /* sort-table: client-side sort and filter over a real table. The table is complete without it. */
  class SortTable extends HTMLElement {
    connectedCallback() {
      var table = this.querySelector("table");
      if (!table || this.dataset.ready) return;
      this.dataset.ready = "1";
      var self = this;
      var bodies = Array.prototype.slice.call(table.tBodies);
      var rows = bodies.reduce(function (all, body) { return all.concat(Array.prototype.slice.call(body.rows)); }, []);
      var body = bodies[0];
      var headers = Array.prototype.slice.call(table.tHead ? table.tHead.rows[0].cells : []);
      headers.forEach(function (th, index) {
        if (th.dataset.sort === "none") return;
        var button = document.createElement("button");
        button.type = "button";
        button.textContent = th.textContent;
        button.setAttribute("aria-label", "Sort by " + th.textContent);
        th.textContent = "";
        th.appendChild(button);
        button.addEventListener("click", function () {
          var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
          headers.forEach(function (h) { h.removeAttribute("aria-sort"); });
          th.setAttribute("aria-sort", dir);
          var numeric = th.dataset.sort === "number";
          var key = function (row) { var cell = row.cells[index]; var text = (cell.dataset.value || cell.textContent).trim(); return numeric ? parseFloat(text) || 0 : text.toLowerCase(); };
          var sorted = rows.slice().sort(function (a, b) { var x = key(a), y = key(b); return x < y ? -1 : x > y ? 1 : 0; });
          if (dir === "descending") sorted.reverse();
          sorted.forEach(function (row) { body.appendChild(row); });
        });
      });
      var filters = this.querySelector(".filters");
      if (filters) {
        filters.querySelectorAll("button[data-filter]").forEach(function (button) {
          button.addEventListener("click", function () {
            filters.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", "false"); });
            button.setAttribute("aria-pressed", "true");
            var want = button.dataset.filter;
            var shown = 0;
            rows.forEach(function (row) { var hit = want === "all" || row.dataset.group === want; row.hidden = !hit; if (hit) shown++; });
            var status = self.querySelector("[data-count]");
            if (status) status.textContent = shown + " of " + rows.length + " rows";
          });
        });
      }
    }
  }
  customElements.define("sort-table", SortTable);

  /* site-search: a form that works as a link to the documentation index without script; with script it
     searches the build-time index (search.json) and lists matching sections. */
  class SiteSearch extends HTMLElement {
    connectedCallback() {
      var form = this.querySelector("form");
      var input = this.querySelector("input[type=search]");
      if (!form || !input || this.dataset.ready) return;
      this.dataset.ready = "1";
      var self = this;
      var list = this.querySelector("ol") || this.appendChild(document.createElement("ol"));
      var status = this.querySelector(".status") || this.appendChild(Object.assign(document.createElement("p"), { className: "status" }));
      status.setAttribute("role", "status");
      var index = null;
      var root = form.dataset.root || "";
      var load = function () { return index ? Promise.resolve(index) : fetch(root + "search.json").then(function (r) { return r.json(); }).then(function (data) { index = data; return data; }); };
      var run = function () {
        var q = input.value.trim().toLowerCase();
        list.textContent = "";
        if (q.length < 2) { status.textContent = ""; return; }
        load().then(function (data) {
          var hits = data.filter(function (entry) { return (entry.title + " " + entry.text).toLowerCase().indexOf(q) !== -1; }).slice(0, 12);
          status.textContent = hits.length ? hits.length + " matching sections" : "No matching sections; the documentation index lists every sheet.";
          hits.forEach(function (hit) {
            var li = document.createElement("li");
            var a = document.createElement("a");
            a.href = root + hit.url;
            a.textContent = hit.title;
            var small = document.createElement("small");
            small.textContent = hit.page;
            a.appendChild(small);
            li.appendChild(a);
            list.appendChild(li);
          });
        }, function () { status.textContent = "Search index unavailable; use the documentation index."; });
      };
      input.addEventListener("input", run);
      form.addEventListener("submit", function (event) { event.preventDefault(); run(); });
    }
  }
  customElements.define("site-search", SiteSearch);

  /* hero-build: the GM200 reference card drawing itself from the circuit board outward. The static figure under
     the canvas is the no-script and reduced-motion state; the canvas is decorative on top of it. */
  class HeroBuild extends HTMLElement {
    connectedCallback() {
      var canvas = this.querySelector("canvas");
      if (!canvas || this.dataset.ready) return;
      this.dataset.ready = "1";
      var self = this;
      var host = this.closest(".hero-section") || this;
      var src = this.dataset.src;
      var ox = parseFloat(this.dataset.x || "0.67"), oy = parseFloat(this.dataset.y || "0.44"), scale = parseFloat(this.dataset.scale || "1");
      var start = null, raf = 0;
      var replay = host.querySelector(".replay");
      if (replay) replay.addEventListener("click", function () { start = null; host.classList.remove("built"); if (reduce) host.classList.add("built"); });
      if (reduce) { host.classList.add("built"); }
      var begin = function () { fetch(src, { priority: "low" }).then(function (r) { return r.json(); }).then(function (d) {
        var q = d.q, n = d.n, e = d.e, parts = d.parts, fx = d.fanAxis[0], fz = d.fanAxis[1];
        var isFan = new Uint8Array(n);
        for (var fi = 0; fi < d.fan.length; fi++) { var p0 = d.fan[fi]; var s0 = p0 === 0 ? 0 : parts[p0 - 1]; for (var k0 = s0; k0 < parts[p0]; k0++) isFan[k0] = 1; }
        var ctx = canvas.getContext("2d");
        var yaw0 = 0.62, pitch0 = -0.5, f = 3.2, buildMs = 14000;
        var P = new Float32Array(n * 6);
        var labels = [
          { t: "Blower fan", x: 0.321, y: 0.07, z: -0.039, dx: 90, dy: -70 },
          { t: "GM200 package", x: -0.032, y: -0.04, z: -0.016, dx: -40, dy: 120 },
          { t: "Heatsink fins", x: -0.12, y: 0.06, z: -0.1, dx: 130, dy: -120 },
          { t: "PCIe bracket", x: -0.49, y: 0.06, z: 0.0, dx: 60, dy: -110 }
        ];
        function rot(x, y, z, yaw, pitch, out, o) {
          var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
          var x2 = cy * x + sy * z, z2 = -sy * x + cy * z;
          out[o] = x2; out[o + 1] = cp * y - sp * z2; out[o + 2] = sp * y + cp * z2;
        }
        function sx(x, z, w, k) { return w * ox + x * (k / (f + z)); }
        function sy(y, z, h, k) { return h * oy - y * (k / (f + z)); }
        var buckets = 7, paths = [], tmp = [0, 0, 0];
        function frame(ts) {
          if (start === null) start = ts;
          var el = ts - start;
          var t = reduce ? 1 : Math.min(1, el / buildMs);
          var ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
          var count = Math.floor(ease * n);
          if (t >= 1) host.classList.add("built");
          var yaw = yaw0 + (reduce ? 0 : Math.sin(ts / 16000) * 0.05);
          var spin = reduce ? 0 : ts * 0.0009;
          var cs = Math.cos(spin), sn = Math.sin(spin);
          var dpr = window.devicePixelRatio || 1;
          var w = canvas.clientWidth, h = canvas.clientHeight;
          if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);
          var k = Math.min(w * 2.0, h * 3.3) * scale;
          for (var i = 0; i < count; i++) {
            var b = i * 6;
            var x1 = e[b] / q, y1 = e[b + 1] / q, z1 = e[b + 2] / q, x2 = e[b + 3] / q, y2 = e[b + 4] / q, z2 = e[b + 5] / q;
            if (isFan[i]) {
              var rx1 = x1 - fx, rz1 = z1 - fz, rx2 = x2 - fx, rz2 = z2 - fz;
              x1 = fx + rx1 * cs - rz1 * sn; z1 = fz + rx1 * sn + rz1 * cs;
              x2 = fx + rx2 * cs - rz2 * sn; z2 = fz + rx2 * sn + rz2 * cs;
            }
            rot(x1, y1, z1, yaw, pitch0, P, b); rot(x2, y2, z2, yaw, pitch0, P, b + 3);
          }
          var pi = 0; while (pi < parts.length && parts[pi] <= count) pi++;
          var partStart = pi === 0 ? 0 : parts[pi - 1];
          var prevStart = pi < 2 ? 0 : parts[pi - 2];
          var settled = count >= n ? n : prevStart;
          for (var bk = 0; bk < buckets; bk++) paths[bk] = new Path2D();
          for (var j = 0; j < settled; j++) {
            var z = (P[j * 6 + 2] + P[j * 6 + 5]) * 0.5;
            var depth = Math.max(0, Math.min(1, (z + 1.1) / 2.2));
            var bk2 = Math.min(buckets - 1, Math.floor((1 - depth) * buckets));
            paths[bk2].moveTo(sx(P[j * 6], P[j * 6 + 2], w, k), sy(P[j * 6 + 1], P[j * 6 + 2], h, k));
            paths[bk2].lineTo(sx(P[j * 6 + 3], P[j * 6 + 5], w, k), sy(P[j * 6 + 4], P[j * 6 + 5], h, k));
          }
          ctx.lineWidth = 1;
          for (var bk3 = 0; bk3 < buckets; bk3++) { ctx.strokeStyle = "rgba(255,255,255," + (0.14 + (bk3 / (buckets - 1)) * 0.5).toFixed(3) + ")"; ctx.stroke(paths[bk3]); }
          if (count > settled) {
            var prev = new Path2D(), cur = new Path2D();
            for (var jj = settled; jj < count; jj++) {
              var tgt = jj < partStart ? prev : cur;
              tgt.moveTo(sx(P[jj * 6], P[jj * 6 + 2], w, k), sy(P[jj * 6 + 1], P[jj * 6 + 2], h, k));
              tgt.lineTo(sx(P[jj * 6 + 3], P[jj * 6 + 5], w, k), sy(P[jj * 6 + 4], P[jj * 6 + 5], h, k));
            }
            ctx.strokeStyle = "rgba(255,212,0,0.45)"; ctx.stroke(prev);
            ctx.strokeStyle = "#FFD400"; ctx.shadowColor = "rgba(255,212,0,0.7)"; ctx.shadowBlur = 5; ctx.stroke(cur); ctx.shadowBlur = 0;
          }
          var la = reduce ? 1 : Math.max(0, Math.min(1, (el - buildMs + 1200) / 1200));
          if (la > 0) {
            ctx.font = '600 13px "Archivo", Helvetica, Arial, sans-serif';
            ctx.textBaseline = "middle";
            for (var li = 0; li < labels.length; li++) {
              var L = labels[li];
              rot(L.x, L.y, L.z, yaw, pitch0, tmp, 0);
              var px = sx(tmp[0], tmp[2], w, k), py = sy(tmp[1], tmp[2], h, k);
              var ex = px + L.dx, ey = py + L.dy;
              ctx.strokeStyle = "rgba(255,255,255," + (0.55 * la).toFixed(3) + ")"; ctx.lineWidth = 1;
              ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey); ctx.lineTo(ex + (L.dx < 0 ? -10 : 10), ey); ctx.stroke();
              ctx.fillStyle = "rgba(255,255,255," + la.toFixed(3) + ")"; ctx.beginPath(); ctx.arc(px, py, 2.5, 0, Math.PI * 2); ctx.fill();
              ctx.textAlign = L.dx < 0 ? "right" : "left";
              var tw = ctx.measureText(L.t).width, tx = ex + (L.dx < 0 ? -16 : 16);
              ctx.fillStyle = "rgba(0,0,0," + (0.8 * la).toFixed(3) + ")"; ctx.fillRect(L.dx < 0 ? tx - tw - 6 : tx - 6, ey - 11, tw + 12, 22);
              ctx.fillStyle = "rgba(255,255,255," + la.toFixed(3) + ")"; ctx.fillText(L.t, tx, ey);
            }
          }
          if (!reduce) raf = requestAnimationFrame(frame);
        }
        self.classList.add("live");
        if (replay && !reduce) replay.hidden = false;
        raf = requestAnimationFrame(frame);
        document.addEventListener("visibilitychange", function () { if (document.hidden) cancelAnimationFrame(raf); else if (!reduce) raf = requestAnimationFrame(frame); });
      }).catch(function () { host.classList.add("built"); }); };
      /* The drawing waits for the page to finish loading so it never competes with first paint. */
      var idle = window.requestIdleCallback || function (fn) { setTimeout(fn, 200); };
      if (document.readyState === "complete") idle(begin); else window.addEventListener("load", function () { idle(begin); }, { once: true });
    }
  }
  customElements.define("hero-build", HeroBuild);
})();

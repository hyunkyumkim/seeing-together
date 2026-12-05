(function () {
  "use strict";
  document.documentElement.classList.add("js");
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var NS = "http://www.w3.org/2000/svg";
  var C1 = "#e0703a", C2 = "#1f6fb2";

  /* ---------------- data ---------------- */
  // assets/results/per_question_results.csv
  var Q = [
    [1, 1, "", "Easy", 0, 76.81, 1, 57.19], [2, 2, "", "Easy", 0, 95.85, 1, 42.63],
    [3, 3, "", "Easy", 0, 92.81, 1, 37.03], [4, 4, "", "Easy", 1, 70.22, 0, 74.67],
    [5, 5, "", "Easy", 0, 66.77, 0, 66.24], [6, 6, "", "Easy", 0, 99.47, 1, 39.92],
    [7, 7, "", "Hard", 1, 50.2, 1, 49.15], [8, 8, "orange", "Hard", 0, 104.25, 1, 38.82],
    [9, 8, "green", "Hard", 0, 127.88, 0, 72.76], [10, 9, "", "Hard", 0, 51.79, 1, 38.21],
    [11, 10, "", "Hard", 1, 110.39, 1, 25.31], [12, 11, "red box", "Hard", 0, 113.97, 1, 29.57],
    [13, 11, "grey car", "Hard", 0, 77.47, 0, 41.36], [14, 12, "orange", "Hard", 0, 75.24, 1, 49.49],
    [15, 12, "wooden", "Hard", 0, 44.54, 1, 43.95], [16, 13, "", "Hard", 1, 65.88, 0, 20.95],
    [17, 14, "grey", "Hard", 0, 74.2, 1, 88.06], [18, 14, "orange", "Hard", 0, 67.09, 1, 54.74]
  ].map(function (r) {
    return { q: r[0], task: r[1], obj: r[2], sc: r[3], rs: r[4], rt: r[5], os: r[6], ot: r[7] };
  });
  // p-values as reported in assets/results/fig2_search_time.pdf
  var PVAL = { Easy: "n.s. (p = 0.094)", Hard: "p = 0.005", Overall: "p < 0.001" };
  var POSE = [
    ["0.5 m, head-on", 2.0, 1.8], ["0.5 m, 30°", 2.1, 1.8], ["0.5 m, 60°", 4.0, 3.3],
    ["1 m, head-on", 16.8, 5.5], ["1 m, 30°", 3.3, 3.1], ["1 m, 60°", 3.4, 3.3],
    ["2 m, head-on", 53, 23], ["2 m, 30°", 120, 6.1], ["3 m, head-on", 108, 90]
  ];

  /* ---------------- helpers ---------------- */
  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, s, cls, anchor) {
    var t = el("text", { x: x, y: y, "text-anchor": anchor || "middle" }, parent);
    if (cls) t.setAttribute("class", cls);
    t.textContent = s;
    return t;
  }
  function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
  function sd(a) { var m = mean(a); return Math.sqrt(a.reduce(function (s, v) { return s + (v - m) * (v - m); }, 0) / (a.length - 1)); }
  function groups() {
    return ["Easy", "Hard", "Overall"].map(function (g) {
      return { name: g, rows: g === "Overall" ? Q : Q.filter(function (r) { return r.sc === g; }) };
    });
  }

  var tip = document.getElementById("tip");
  function showTip(e, html) {
    tip.innerHTML = html;
    tip.classList.add("show");
    var x = e.clientX + 14, y = e.clientY + 14, w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > innerWidth - 8) x = e.clientX - w - 14;
    if (y + h > innerHeight - 8) y = e.clientY - h - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.classList.remove("show"); }
  function hover(node, html, chart, marks) {
    node.addEventListener("mousemove", function (e) {
      showTip(e, html);
      if (chart) { chart.classList.add("dim"); marks.forEach(function (m) { m.classList.add("on"); }); }
    });
    node.addEventListener("mouseleave", function () {
      hideTip();
      if (chart) { chart.classList.remove("dim"); marks.forEach(function (m) { m.classList.remove("on"); }); }
    });
  }
  function sw(c) { return '<span class="sw" style="background:' + c + '"></span>'; }

  /* ---------------- success-rate chart ---------------- */
  function srChart() {
    var host = document.getElementById("srChart");
    if (!host) return;
    var W = 520, H = 300, L = 40, R = 8, T = 34, B = 44, ph = H - T - B, pw = W - L - R;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, "aria-hidden": "true" }, host);
    var defs = el("defs", {}, svg);
    var pat = el("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
    el("rect", { width: 6, height: 6, fill: "#fff" }, pat);
    el("rect", { width: 3.4, height: 6, fill: C1 }, pat);
    [0, 25, 50, 75, 100].forEach(function (v) {
      var y = T + ph - v / 100 * ph;
      el("line", { x1: L, x2: W - R, y1: y, y2: y, class: "grid" }, svg);
      txt(svg, L - 8, y + 4, v + "%", "", "end");
    });
    var gs = groups(), gw = pw / gs.length, bw = 46, gap = 2, bars = [];
    gs.forEach(function (g, i) {
      var cx = L + gw * i + gw / 2;
      var n = g.rows.length;
      var rs = g.rows.filter(function (r) { return r.rs; }).length;
      var os = g.rows.filter(function (r) { return r.os; }).length;
      [[rs, "url(#hatch)", C1, "Robot-only", cx - bw - gap / 2], [os, C2, C2, "Seeing Together", cx + gap / 2]].forEach(function (b) {
        var v = b[0] / n * 100, h = v / 100 * ph, y = T + ph - h;
        var g2 = el("g", { class: "mark" }, svg);
        var path = el("path", { d: rpath(b[4], T + ph, bw, 0), fill: b[1], stroke: b[2], "stroke-width": 1 }, g2);
        var lab = txt(g2, b[4] + bw / 2, y - 18, v.toFixed(1) + "%", "val");
        var sub = txt(g2, b[4] + bw / 2, y - 5, "(" + b[0] + "/" + n + ")", "sub");
        bars.push({ path: path, x: b[4], h: h, labs: [lab, sub] });
        var hit = el("rect", { x: b[4] - 1, y: T, width: bw + 2, height: ph, class: "hit" }, svg);
        hover(hit, sw(b[2]) + "<b>" + b[3] + "</b> · " + g.name + "<br>" + b[0] + " of " + n + " found (" + v.toFixed(1) + "%)", host, [g2]);
      });
      txt(svg, cx, H - B + 20, g.name, "val");
      txt(svg, cx, H - B + 35, "n = " + n, "sub");
    });
    el("line", { x1: L, x2: W - R, y1: T + ph, y2: T + ph, class: "axis" }, svg);
    function rpath(x, base, w, h) {
      var r = Math.min(4, h);
      return "M" + x + "," + base + "V" + (base - h + r) + "Q" + x + "," + (base - h) + " " + (x + r) + "," + (base - h) +
        "H" + (x + w - r) + "Q" + (x + w) + "," + (base - h) + " " + (x + w) + "," + (base - h + r) + "V" + base + "Z";
    }
    function grow() {
      var t0 = null;
      function step(ts) {
        if (!t0) t0 = ts;
        var k = reduce ? 1 : Math.min(1, (ts - t0) / 900), e = 1 - Math.pow(1 - k, 3);
        bars.forEach(function (b) {
          b.path.setAttribute("d", rpath(b.x, T + ph, bw, b.h * e));
          b.labs.forEach(function (l) { l.style.opacity = k > .6 ? 1 : 0; });
        });
        if (k < 1) requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    }
    bars.forEach(function (b) { b.labs.forEach(function (l) { l.style.opacity = 0; l.style.transition = "opacity .3s"; }); });
    onVisible(host, grow);
  }

  /* ---------------- search-time chart ---------------- */
  function stChart() {
    var host = document.getElementById("stChart");
    if (!host) return;
    var W = 520, H = 300, L = 40, R = 8, T = 34, B = 44, ph = H - T - B, pw = W - L - R, max = 160;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, "aria-hidden": "true" }, host);
    function Y(v) { return T + ph - v / max * ph; }
    [0, 40, 80, 120, 160].forEach(function (v) {
      el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" }, svg);
      txt(svg, L - 8, Y(v) + 4, v + "s", "", "end");
    });
    var gs = groups(), gw = pw / gs.length;
    gs.forEach(function (g, i) {
      var cx = L + gw * i + gw / 2;
      [["rt", "rs", C1, "Robot-only", cx - 34], ["ot", "os", C2, "Ours", cx + 34]].forEach(function (s) {
        var vals = g.rows.map(function (r) { return r[s[0]]; });
        var m = mean(vals), d = sd(vals);
        var gm = el("g", { class: "mark" }, svg);
        // dots, jittered deterministically
        g.rows.forEach(function (r, j) {
          var jx = s[4] + (s[2] === C1 ? 12 : 12) + ((j * 37) % 11 - 5) * 1.6;
          var ok = r[s[1]];
          var c = el("circle", { cx: jx, cy: Y(r[s[0]]), r: 4.5, fill: ok ? s[2] : "#fff", stroke: s[2], "stroke-width": 1.6, class: "mark" }, svg);
          var hit = el("circle", { cx: jx, cy: Y(r[s[0]]), r: 8, class: "hit" }, svg);
          hover(hit, sw(s[2]) + "<b>" + s[3] + "</b> · Q" + r.q + " (task " + r.task + (r.obj ? ", " + r.obj : "") + ")<br>" +
            r[s[0]].toFixed(1) + " s · " + (ok ? "found" : "not found"), host, [c]);
        });
        // mean ± sd
        var mx = s[4] - 8;
        el("line", { x1: mx, x2: mx, y1: Y(m - d), y2: Y(m + d), stroke: "#1e2430", "stroke-width": 1.5 }, gm);
        [m - d, m + d].forEach(function (v) { el("line", { x1: mx - 4, x2: mx + 4, y1: Y(v), y2: Y(v), stroke: "#1e2430", "stroke-width": 1.5 }, gm); });
        el("rect", { x: mx - 5, y: Y(m) - 5, width: 10, height: 10, transform: "rotate(45 " + mx + " " + Y(m) + ")", fill: s[2], stroke: "#fff", "stroke-width": 2 }, gm);
        var hit2 = el("rect", { x: mx - 9, y: Y(m + d), width: 18, height: Y(m - d) - Y(m + d), class: "hit" }, svg);
        hover(hit2, sw(s[2]) + "<b>" + s[3] + "</b> · " + g.name + "<br>mean " + m.toFixed(2) + " s ± " + d.toFixed(2) + " (n = " + vals.length + ")", host, [gm]);
      });
      // significance bracket
      var top = Math.max.apply(null, g.rows.map(function (r) { return Math.max(r.rt, r.ot); }));
      var by = Y(top) - 12;
      el("path", { d: "M" + (cx - 30) + "," + (by + 5) + "V" + by + "H" + (cx + 46) + "V" + (by + 5), fill: "none", stroke: "#8a94a3" }, svg);
      txt(svg, cx + 8, by - 5, PVAL[g.name], "sub");
      txt(svg, cx, H - B + 20, g.name, "val");
      txt(svg, cx, H - B + 35, "n = " + g.rows.length, "sub");
    });
    el("line", { x1: L, x2: W - R, y1: T + ph, y2: T + ph, class: "axis" }, svg);
  }

  /* ---------------- pose chart + table ---------------- */
  function poseChart() {
    var host = document.getElementById("poseChart"), tb = document.querySelector("#poseTable tbody");
    if (!host) return;
    var fills = [];
    POSE.forEach(function (p) {
      var row = document.createElement("div");
      row.className = "hrow";
      row.innerHTML = '<div class="lab">' + p[0] + '</div><div class="hbars">' +
        [[p[1], "var(--c-one)", "One tag"], [p[2], "var(--c-two)", "Two tags"]].map(function (b) {
          return '<div class="hline"><div class="htrack"><i data-w="' + (b[0] / 120 * 100) + '" style="background:' + b[1] + '" data-tip="' + b[2] + " · " + p[0] + ": " + b[0] + ' cm"></i></div><em>' + b[0] + "</em></div>";
        }).join("") + "</div>";
      host.appendChild(row);
      if (tb) {
        var tr = document.createElement("tr");
        tr.innerHTML = "<td>" + p[0] + "</td><td>" + p[1] + "</td><td>" + p[2] + "</td>";
        tb.appendChild(tr);
      }
    });
    host.querySelectorAll("i").forEach(function (i) {
      fills.push(i);
      i.addEventListener("mousemove", function (e) { showTip(e, i.getAttribute("data-tip")); });
      i.addEventListener("mouseleave", hideTip);
    });
    onVisible(host, function () { fills.forEach(function (i) { i.style.width = i.getAttribute("data-w") + "%"; }); });
  }

  /* ---------------- visibility helpers ---------------- */
  function onVisible(node, fn) {
    if (!("IntersectionObserver" in window)) return fn();
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { fn(); io.disconnect(); } });
    }, { threshold: 0.3 });
    io.observe(node);
  }
  function reveals() {
    var els = document.querySelectorAll(".reveal");
    if (!("IntersectionObserver" in window)) { els.forEach(function (e) { e.classList.add("in"); }); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { threshold: 0.08, rootMargin: "0px 0px -40px 0px" });
    els.forEach(function (e) { io.observe(e); });
  }
  function counters() {
    document.querySelectorAll(".count").forEach(function (n) {
      var to = parseFloat(n.getAttribute("data-to")), dec = +n.getAttribute("data-dec");
      if (reduce) return;
      n.textContent = (0).toFixed(dec);
      onVisible(n, function () {
        var t0 = null;
        function step(ts) {
          if (!t0) t0 = ts;
          var k = Math.min(1, (ts - t0) / 1200), e = 1 - Math.pow(1 - k, 3);
          n.textContent = (to * e).toFixed(dec);
          if (k < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
      });
    });
  }

  /* ---------------- nav + lightbox ---------------- */
  function nav() {
    var navEl = document.querySelector(".nav");
    var links = Array.prototype.slice.call(document.querySelectorAll(".nav-links a"));
    var secs = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
    function onScroll() {
      navEl.classList.toggle("scrolled", scrollY > 10);
      var cur = -1;
      secs.forEach(function (s, i) { if (s && s.getBoundingClientRect().top < 140) cur = i; });
      links.forEach(function (a, i) { a.classList.toggle("active", i === cur); });
    }
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
  function lightbox() {
    var dlg = document.getElementById("lightbox");
    if (!dlg || !dlg.showModal) return;
    var img = dlg.querySelector("img");
    document.querySelectorAll("[data-zoom]").forEach(function (b) {
      b.addEventListener("click", function () {
        img.src = b.getAttribute("data-zoom");
        img.alt = b.querySelector("img").alt;
        dlg.showModal();
      });
    });
    dlg.querySelector(".lb-close").addEventListener("click", function () { dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
  }

  function demoSeek() {
    var v = document.querySelector("#demo video");
    if (!v) return;
    var btns = Array.prototype.slice.call(document.querySelectorAll(".seek"));
    var items = btns.map(function (b) {
      var li = b.closest("li");
      li.style.setProperty("--c", b.style.getPropertyValue("--c"));
      return { li: li, t: +b.getAttribute("data-t") };
    });
    btns.forEach(function (b) {
      b.addEventListener("click", function () {
        v.currentTime = +b.getAttribute("data-t");
        v.play();
      });
    });
    function update() {
      var t = v.currentTime, end = v.duration || 60;
      items.forEach(function (it, i) {
        var t1 = i + 1 < items.length ? items[i + 1].t : end;
        var on = t >= it.t && t < t1 && (t > 0 || !v.paused);
        var p = t <= it.t ? 0 : t >= t1 ? 100 : (t - it.t) / (t1 - it.t) * 100;
        it.li.classList.toggle("active", on);
        it.li.style.setProperty("--p", (t > 0 ? p : 0) + "%");
      });
    }
    v.addEventListener("timeupdate", update);
    v.addEventListener("seeked", update);
  }

  srChart(); stChart(); poseChart(); demoSeek();
  reveals(); counters(); nav(); lightbox();
})();

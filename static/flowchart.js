/* ============================================================
   flowchart view
   /api/flowchart (flowchart.py) says what the code's boxes are; this lays
   them out and draws them as SVG, and lights up the box the stepper is on.

   The layout leans on Python having no goto: every block has one way in at its
   top centre and at most one way out at its bottom centre, so blocks stack and
   nest like the code does. A block is measured first (how far it reaches left
   and right of its axis, how tall it is) and then placed:

     if     the diamond, one branch straight down, the other off to one side,
            meeting again under the taller of the two
     loop   the diamond, the body below it, a lane on the left back up into the
            diamond, a lane on the right for False (and break) back to the axis
     break / continue  a line across into the loop's right / left lane

   The one choice it makes: a branch that ends in break / return goes to the
   side (towards the lane), and one that ends in continue goes to the left, so
   the normal path stays straight and those lines need not cross anything.

   What comes from the server is the visitor's code talking, so it is checked
   on the way in and only ever drawn as text.

   app.js drives it through Flowchart.mount(el) and Flowchart.update({...}).
   ============================================================ */

const Flowchart = (() => {
  /* ---------------- sizes ---------------- */
  const FONT_SIZE = 13;
  const ROW_H = 19;          // one line of code in a box
  const PAD_X = 14;
  const PAD_Y = 9;
  const MIN_BOX_W = 96;
  const TERM_H = 38;         // start / end
  const TERM_PAD = 24;
  const SKEW = 12;           // how far the input/output parallelogram leans
  const DIA_H = 54;
  const MIN_DIA_W = 112;
  const GAP = 32;            // a plain arrow between two blocks
  const JUMP_GAP = 16;       // before a break / continue turns off
  const SIDE_GAP = 40;       // between an if's two branches
  const LANE_GAP = 26;       // a loop's lanes, out from its body
  const LOOP_BACK = 16;      // under a loop body, before the line turns back up
  const MERGE = 18;          // under the taller branch, where the two meet
  const LABEL_ROOM = 46;     // "False" past a diamond's corner
  const JUMP_ROOM = 64;      // a break / continue straight off a diamond's corner
  const MAX_TEXT_W = 340;    // longer code is cut short (the full text is in the tooltip)
  const MAX_COND_W = 250;
  const GROUP_MAX = 4;       // statements of one kind in a row share a box, up to this many
  const CHART_GAP = 72;
  const MARGIN = 24;
  const TITLE_H = 30;
  const MIN_ZOOM = 0.3;
  const MAX_ZOOM = 2;
  const SVG_NS = "http://www.w3.org/2000/svg";

  /* ---------------- measuring text ----------------
     in the same font the boxes are drawn in: the page's --mono */
  let measureCtx = null;
  let measureFont = "";
  const widthCache = new Map();

  function codeFont() {
    const mono = getComputedStyle(document.documentElement).getPropertyValue("--mono").trim();
    return `${FONT_SIZE}px ${mono || "ui-monospace, Consolas, monospace"}`;
  }

  function textWidth(s) {
    const hit = widthCache.get(s);
    if (hit !== undefined) return hit;
    if (!measureCtx) {
      measureCtx = document.createElement("canvas").getContext("2d");
      measureFont = codeFont();
    }
    let w;
    if (measureCtx) {
      measureCtx.font = measureFont;
      w = measureCtx.measureText(s).width;
    } else {
      w = s.length * FONT_SIZE * 0.6;
    }
    if (widthCache.size > 4000) widthCache.clear();
    widthCache.set(s, w);
    return w;
  }

  /* s, or as much of it as fits in max, with an ellipsis */
  function fitText(s, max) {
    if (textWidth(s) <= max) return s;
    let lo = 0;
    let hi = s.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (textWidth(`${s.slice(0, mid)}…`) <= max) lo = mid;
      else hi = mid - 1;
    }
    return `${s.slice(0, lo)}…`;
  }

  /* ---------------- what the server sent, checked ---------------- */
  function cleanLines(v) {
    return Array.isArray(v) && v.length === 2 && Number.isInteger(v[0]) && Number.isInteger(v[1])
      ? [v[0], v[1]]
      : null;
  }
  const str = (v) => (typeof v === "string" ? v : "");

  /* also where statements in a row share a box: same shape, up to GROUP_MAX */
  function cleanBlocks(list, depth = 0) {
    const out = [];
    if (!Array.isArray(list) || depth > 80) return out;
    for (const b of list) {
      if (!b || typeof b !== "object") continue;
      const lines = cleanLines(b.lines);
      switch (b.t) {
        case "stmt": {
          const shape = b.shape === "io" ? "io" : "process";
          const row = { text: str(b.text), lines };
          const last = out[out.length - 1];
          if (last && last.t === "box" && last.shape === shape && last.rows.length < GROUP_MAX) last.rows.push(row);
          else out.push({ t: "box", shape, rows: [row] });
          break;
        }
        case "if":
          out.push({
            t: "if",
            cond: str(b.cond),
            lines,
            then: cleanBlocks(b.then, depth + 1),
            else: cleanBlocks(b.else, depth + 1),
          });
          break;
        case "loop":
          out.push({
            t: "loop",
            kind: b.kind === "for" ? "for" : "while",
            cond: str(b.cond),
            lines,
            body: cleanBlocks(b.body, depth + 1),
            orelse: cleanBlocks(b.orelse, depth + 1),
          });
          break;
        case "break":
        case "continue":
          out.push({ t: b.t, lines });
          break;
        case "end":
          out.push({ t: "end", text: str(b.text), lines });
          break;
        default:
          break;
      }
    }
    return out;
  }

  /* ---------------- measure: sizes relative to the block's own axis ----------------
     every measured block has wl / wr (reach left / right of its axis), h, falls
     (can the flow come out of the bottom) and jump (what it ends with, if it ends
     in a break / continue / return) */

  const isJump = (t) => t === "break" || t === "continue";

  function measureSeq(blocks) {
    const items = blocks.map(measureBlock);
    const gaps = items.map((it, i) => (i === 0 ? 0 : isJump(it.t) ? JUMP_GAP : GAP));
    let h = 0;
    let wl = 0;
    let wr = 0;
    items.forEach((it, i) => {
      h += gaps[i] + it.h;
      wl = Math.max(wl, it.wl);
      wr = Math.max(wr, it.wr);
    });
    const last = items[items.length - 1];
    return {
      t: "seq",
      items,
      gaps,
      h,
      wl,
      wr,
      falls: items.every((it) => it.falls),
      jump: last ? last.jump : null,
    };
  }

  function measureDiamond(cond) {
    const text = fitText(cond || " ", MAX_COND_W);
    const w = Math.max(MIN_DIA_W, Math.ceil(textWidth(text) * 1.45 + 36));
    return { text, dw: w, dh: DIA_H };
  }

  function measureBlock(b) {
    switch (b.t) {
      case "box": {
        const rows = b.rows.map((r) => ({ ...r, shown: fitText(r.text || " ", MAX_TEXT_W) }));
        const tw = Math.max(...rows.map((r) => textWidth(r.shown)));
        const skew = b.shape === "io" ? SKEW : 0;
        const w = Math.max(MIN_BOX_W, Math.ceil(tw) + 2 * PAD_X + 2 * skew);
        const h = rows.length * ROW_H + 2 * PAD_Y;
        return { ...b, rows, tw, w, h, wl: w / 2, wr: w / 2, falls: true, jump: null };
      }

      case "end": {
        const shown = fitText(b.text || "return", MAX_TEXT_W);
        const w = Math.max(MIN_BOX_W, Math.ceil(textWidth(shown)) + 2 * TERM_PAD);
        return { ...b, shown, w, h: TERM_H, wl: w / 2, wr: w / 2, falls: false, jump: "end" };
      }

      case "break":
      case "continue":
        return { ...b, h: 0, wl: 0, wr: 0, falls: false, jump: b.t };

      case "if": {
        const { text, dw, dh } = measureDiamond(b.cond);
        const T = measureSeq(b.then);
        const E = measureSeq(b.else);
        /* the branch that jumps away goes to the side, the other stays on the axis */
        let mainIsThen = true;
        let M = T;
        let S = E;
        if (T.jump && !E.jump) {
          mainIsThen = false;
          M = E;
          S = T;
        }
        const dir = S.jump === "continue" ? -1 : 1;
        const sideOnlyJump = S.items.length === 1 && isJump(S.items[0].t);
        const bodyTop = dh + GAP;
        /* an empty branch is just the line on down */
        const mainEnd = M.items.length ? bodyTop + M.h : dh;
        const mFar = dir > 0 ? M.wr : M.wl;
        const sNear = dir > 0 ? S.wl : S.wr;
        const sFar = dir > 0 ? S.wr : S.wl;

        let xsAbs;
        if (sideOnlyJump) xsAbs = dw / 2;
        else if (!S.items.length) xsAbs = Math.max(mFar + SIDE_GAP / 2, dw / 2 + 22);
        else xsAbs = Math.max(mFar + SIDE_GAP + sNear, dw / 2 + 22);

        const sideEnd = sideOnlyJump ? 0 : bodyTop + S.h;
        const yMerge = Math.max(mainEnd, sideEnd) + MERGE;
        const falls = M.falls || S.falls;
        /* a merge line is only needed when the side branch comes back */
        const h = S.falls ? yMerge : Math.max(mainEnd, sideEnd);
        const sideReach = sideOnlyJump
          ? dw / 2 + JUMP_ROOM
          : Math.max(dw / 2 + LABEL_ROOM, xsAbs + (S.items.length ? sFar : 0));
        const wl = dir > 0 ? Math.max(M.wl, dw / 2) : Math.max(M.wl, sideReach);
        const wr = dir > 0 ? Math.max(M.wr, sideReach) : Math.max(M.wr, dw / 2);
        return {
          ...b,
          text,
          dw,
          dh,
          M,
          S,
          mainIsThen,
          dir,
          sideOnlyJump,
          xs: dir * xsAbs,
          bodyTop,
          yMerge,
          h,
          wl,
          wr,
          falls,
          jump: falls ? null : M.jump || S.jump,
        };
      }

      case "loop": {
        const { text, dw, dh } = measureDiamond(b.cond);
        const B = measureSeq(b.body);
        const O = measureSeq(b.orelse);
        const bodyTop = dh + GAP;
        const bodyEnd = bodyTop + B.h;
        const xL = -(Math.max(B.wl, dw / 2) + LANE_GAP);
        const xR = Math.max(B.wr + LANE_GAP, dw / 2 + LABEL_ROOM);
        const backY = bodyEnd + LOOP_BACK;
        const yEnd = (B.falls ? backY : bodyEnd) + MERGE + 4;
        let h = yEnd;
        let xB = xR;
        let oTop = 0;
        if (O.items.length) {
          oTop = yEnd + GAP;
          h = oTop + O.h + MERGE;
          xB = Math.max(xR + 16, O.wr + LANE_GAP);
        }
        return {
          ...b,
          text,
          dw,
          dh,
          B,
          O,
          bodyTop,
          xL,
          xR,
          xB,
          backY,
          yEnd,
          oTop,
          h,
          wl: Math.max(-xL, O.wl) + 4,
          wr: Math.max(xR, xB, O.wr) + 4,
          falls: true,
          jump: null,
        };
      }

      default:
        return { ...b, h: 0, wl: 0, wr: 0, falls: true, jump: null };
    }
  }

  function measureChart(c) {
    const module = c.kind === "module";
    const body = measureSeq(c.body);
    const startText = module ? "Start" : fitText(c.title || c.name || "function", MAX_TEXT_W);
    const endText = module ? "End" : "return";
    const sw = Math.max(MIN_BOX_W, Math.ceil(textWidth(startText)) + 2 * TERM_PAD);
    const ew = Math.max(MIN_BOX_W, Math.ceil(textWidth(endText)) + 2 * TERM_PAD);
    const bodyTop = TERM_H + GAP;
    const endTop = body.items.length ? bodyTop + body.h + GAP : bodyTop;
    return {
      module,
      name: c.name,
      line: c.line,
      title: module ? "Main program" : `Function ${c.name}`,
      body,
      startText,
      startFull: module ? "" : c.title,
      endText,
      sw,
      ew,
      bodyTop,
      endTop,
      h: body.falls ? endTop + TERM_H : bodyTop + body.h,
      wl: Math.max(sw / 2, ew / 2, body.wl),
      wr: Math.max(sw / 2, ew / 2, body.wr),
    };
  }

  /* ---------------- place: absolute coordinates ----------------
     place(block, X, Y, open, ctx): the block's entry is (X, Y). open is the line
     still being drawn towards it (a list of points, null when nothing reaches
     it); the block finishes it, and returns the line leaving its bottom -- or
     null when nothing comes out. */

  function emit(ctx, pts, arrow) {
    const clean = [];
    for (const p of pts) {
      const last = clean[clean.length - 1];
      if (last && Math.abs(last[0] - p[0]) < 0.01 && Math.abs(last[1] - p[1]) < 0.01) continue;
      clean.push(p);
    }
    if (clean.length < 2) return;
    ctx.edges.push({ pts: clean, arrow });
  }

  function placeSeq(S, X, Y, open, ctx) {
    let y = Y;
    let cur = open;
    S.items.forEach((it, i) => {
      y += S.gaps[i];
      cur = placeBlock(it, X, y, cur, ctx);
      y += it.h;
    });
    return cur;
  }

  function placeBlock(b, X, Y, open, ctx) {
    switch (b.t) {
      case "box": {
        if (open) emit(ctx, [...open, [X, Y]], true);
        ctx.shapes.push({ kind: b.shape, x: X, y: Y, w: b.w, h: b.h, rows: b.rows, tw: b.tw });
        return [[X, Y + b.h]];
      }

      case "end": {
        if (open) emit(ctx, [...open, [X, Y]], true);
        ctx.shapes.push({
          kind: "terminal",
          x: X,
          y: Y,
          w: b.w,
          h: b.h,
          text: b.shown,
          full: b.text,
          lines: b.lines,
        });
        return null;
      }

      case "break":
      case "continue": {
        const loop = ctx.loops[ctx.loops.length - 1];
        if (!loop) return null; /* not in a loop: Python would not have parsed it */
        const tx = b.t === "break" ? loop.breakX : loop.contX;
        if (open) emit(ctx, [...open, [X, Y], [tx, Y]], true);
        (b.t === "break" ? loop.breakYs : loop.contYs).push(Y);
        ctx.jumps.push({ kind: b.t, x: (X + tx) / 2, y: Y, lines: b.lines });
        return null;
      }

      case "if": {
        const { dw, dh, dir } = b;
        const ym = Y + dh / 2;
        const vx = X + (dir * dw) / 2;
        if (open) emit(ctx, [...open, [X, Y]], true);
        ctx.shapes.push({ kind: "decision", x: X, y: Y, w: dw, h: dh, text: b.text, full: b.cond, lines: b.lines });

        const mainOut = placeSeq(b.M, X, Y + b.bodyTop, [[X, Y + dh]], ctx);
        const sideX = X + b.xs;
        const sideOut = b.sideOnlyJump
          ? placeSeq(b.S, vx, ym, [[vx, ym]], ctx)
          : placeSeq(b.S, sideX, Y + b.bodyTop, [[vx, ym], [sideX, ym]], ctx);

        ctx.labels.push({ x: X + 7, y: Y + dh + 13, anchor: "start", text: b.mainIsThen ? "True" : "False" });
        ctx.labels.push({
          x: vx + dir * 7,
          y: ym - 7,
          anchor: dir > 0 ? "start" : "end",
          text: b.mainIsThen ? "False" : "True",
        });

        const yM = Y + b.yMerge;
        if (sideOut) {
          emit(ctx, [...sideOut, [sideX, yM], [X, yM]], true);
          if (mainOut) {
            ctx.dots.push([X, yM]);
            return [...mainOut, [X, yM]];
          }
          return [[X, yM]];
        }
        return mainOut ? [...mainOut, [X, Y + b.h]] : null;
      }

      case "loop": {
        const { dw, dh } = b;
        const ym = Y + dh / 2;
        if (open) emit(ctx, [...open, [X, Y]], true);
        ctx.shapes.push({
          kind: "decision",
          loop: true,
          x: X,
          y: Y,
          w: dw,
          h: dh,
          text: b.text,
          full: b.cond,
          lines: b.lines,
        });

        const loop = { breakX: X + b.xB, contX: X + b.xL, breakYs: [], contYs: [] };
        ctx.loops.push(loop);
        const bodyOut = placeSeq(b.B, X, Y + b.bodyTop, [[X, Y + dh]], ctx);
        ctx.loops.pop();

        ctx.labels.push({ x: X + 7, y: Y + dh + 13, anchor: "start", text: "True" });
        ctx.labels.push({ x: X + dw / 2 + 7, y: ym - 7, anchor: "start", text: "False" });

        /* back up the left lane into the diamond */
        const lx = X + b.xL;
        const backY = Y + b.backY;
        if (bodyOut) {
          emit(ctx, [...bodyOut, [X, backY], [lx, backY], [lx, ym], [X - dw / 2, ym]], true);
        } else if (loop.contYs.length) {
          emit(ctx, [[lx, Math.max(...loop.contYs)], [lx, ym], [X - dw / 2, ym]], true);
        }

        /* False: down the right lane and back to the axis under the loop */
        const rx = X + b.xR;
        const yE = Y + b.yEnd;
        const falsePath = [[X + dw / 2, ym], [rx, ym], [rx, yE], [X, yE]];
        if (!b.O.items.length) return falsePath;

        /* for/while ... else: the else runs on the way out by False, a break
           skips it along a lane of its own */
        const oOut = placeSeq(b.O, X, Y + b.oTop, falsePath, ctx);
        const yF = Y + b.h; /* the bottom of the block */
        if (loop.breakYs.length) {
          const bx = X + b.xB;
          emit(ctx, [[bx, Math.min(...loop.breakYs)], [bx, yF], [X, yF]], true);
          if (oOut) {
            ctx.dots.push([X, yF]);
            return [...oOut, [X, yF]];
          }
          return [[X, yF]];
        }
        return oOut ? [...oOut, [X, yF]] : null;
      }

      default:
        return open;
    }
  }

  function layoutCharts(rawCharts) {
    const charts = rawCharts
      .filter((c) => c && typeof c === "object")
      .map((c) => ({
        kind: c.kind === "function" ? "function" : "module",
        name: str(c.name),
        title: str(c.title),
        line: Number.isInteger(c.line) ? c.line : null,
        body: cleanBlocks(c.body),
      }));
    /* a file of nothing but functions: their charts are the whole story */
    const shown = charts.filter(
      (c, i) => !(c.kind === "module" && !c.body.length && charts.length > 1 && i === 0)
    );
    const measured = shown.map(measureChart);
    const ctx = { shapes: [], edges: [], labels: [], dots: [], jumps: [], loops: [], titles: [] };
    const titled = measured.length > 1;
    const top = MARGIN + (titled ? TITLE_H : 0);
    let x = MARGIN;
    let H = 0;

    for (const m of measured) {
      const X = x + m.wl;
      if (titled) ctx.titles.push({ x, y: MARGIN + 12, text: m.title });

      ctx.shapes.push({
        kind: "terminal",
        x: X,
        y: top,
        w: m.sw,
        h: TERM_H,
        text: m.startText,
        full: m.startFull,
        ui: m.module,
      });
      const out = placeSeq(m.body, X, top + m.bodyTop, [[X, top + TERM_H]], ctx);
      if (out) {
        emit(ctx, [...out, [X, top + m.endTop]], true);
        ctx.shapes.push({
          kind: "terminal",
          x: X,
          y: top + m.endTop,
          w: m.ew,
          h: TERM_H,
          text: m.endText,
          ui: m.module,
          programEnd: m.module,
        });
      }
      H = Math.max(H, top + m.h);
      x += m.wl + m.wr + CHART_GAP;
    }

    return {
      ...ctx,
      W: Math.ceil(Math.max(x - CHART_GAP + MARGIN, 160)),
      H: Math.ceil(H + MARGIN),
    };
  }

  /* ---------------- which boxes the stepper is on ----------------
     cur = the next line to execute (pink), prev = the line that just executed
     (green), err = the line that raised (red) -- the same marks as the editor */

  const inRange = (r, line) => Boolean(r) && line != null && line >= r[0] && line <= r[1];

  /* "err" outranks "cur" outranks "prev", as in the editor */
  function lineState(range, mark) {
    if (inRange(range, mark.err)) return "err";
    if (mark.cur != null && inRange(range, mark.cur)) return "cur";
    if (mark.prev != null && inRange(range, mark.prev)) return "prev";
    return null;
  }

  const RANK = { err: 3, cur: 2, prev: 1 };
  const strongest = (states) => states.reduce((best, s) => (s && (!best || RANK[s] > RANK[best]) ? s : best), null);

  function shapeState(s, mark) {
    if (s.programEnd) return mark.finished ? "cur" : null;
    if (s.rows) return strongest(s.rows.map((r) => lineState(r.lines, mark)));
    return lineState(s.lines, mark);
  }

  /* ---------------- drawing ---------------- */

  function node(tag, attrs, cls) {
    const n = document.createElementNS(SVG_NS, tag);
    if (cls) n.setAttribute("class", cls);
    Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
    return n;
  }

  function textNode(cls, x, y, text, anchor) {
    const t = node("text", { x, y }, cls);
    if (anchor) t.setAttribute("text-anchor", anchor);
    t.textContent = text;
    return t;
  }

  function outline(s, cls) {
    const left = s.x - s.w / 2;
    const t = s.y;
    switch (s.kind) {
      case "terminal":
        return node("rect", { x: left, y: t, width: s.w, height: s.h, rx: s.h / 2 }, cls);
      case "io":
        return node("polygon", {
          points: `${left + SKEW},${t} ${left + s.w},${t} ${left + s.w - SKEW},${t + s.h} ${left},${t + s.h}`,
        }, cls);
      case "decision":
        return node("polygon", {
          points: `${s.x},${t} ${s.x + s.w / 2},${t + s.h / 2} ${s.x},${t + s.h} ${s.x - s.w / 2},${t + s.h / 2}`,
        }, cls);
      default:
        return node("rect", { x: left, y: t, width: s.w, height: s.h, rx: 3 }, cls);
    }
  }

  function lineLabel(lines) {
    if (!lines) return "";
    return lines[0] === lines[1] ? `line ${lines[0]}` : `lines ${lines[0]}–${lines[1]}`;
  }

  function drawShape(s, mark) {
    const state = shapeState(s, mark);
    const g = node("g", null, `fc-node fc-${s.kind}${s.loop ? " fc-loop" : ""}${state ? ` is-${state}` : ""}`);

    if (s.rows) {
      const skew = s.kind === "io" ? SKEW : 0;
      const textX = s.x - s.tw / 2;
      const multi = s.rows.length > 1;
      const tip = node("title");
      tip.textContent = s.rows.map((r) => `${lineLabel(r.lines)}: ${r.text}`).join("\n");
      g.appendChild(tip);
      g.appendChild(outline(s, "fc-shape"));
      if (!multi && state) g.appendChild(outline(s, `fc-mark is-${state}`));
      s.rows.forEach((r, i) => {
        const rs = multi ? lineState(r.lines, mark) : null;
        const ry = s.y + PAD_Y + i * ROW_H;
        if (rs) {
          g.appendChild(node("rect", {
            x: s.x - s.w / 2 + skew + 3,
            y: ry,
            width: s.w - 2 * skew - 6,
            height: ROW_H,
            rx: 3,
          }, `fc-mark is-${rs}`));
        }
        g.appendChild(textNode(`fc-text${rs ? ` is-${rs}` : ""}`, textX, ry + ROW_H / 2, r.shown));
      });
      return g;
    }

    const tipText = [lineLabel(s.lines), s.full || s.text].filter(Boolean).join(": ");
    if (tipText) {
      const tip = node("title");
      tip.textContent = tipText;
      g.appendChild(tip);
    }
    g.appendChild(outline(s, "fc-shape"));
    if (state) g.appendChild(outline(s, `fc-mark is-${state}`));
    g.appendChild(textNode(`fc-text${s.ui ? " fc-text-ui" : ""}`, s.x, s.y + s.h / 2, s.text, "middle"));
    return g;
  }

  /* the line, stopped short under the arrowhead, and the arrowhead */
  function edgeGeometry(e) {
    const pts = e.pts.map((p) => [...p]);
    let head = null;
    if (e.arrow) {
      const [x2, y2] = pts[pts.length - 1];
      const [x1, y1] = pts[pts.length - 2];
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;
      const L = 8;
      const W = 4.2;
      const bx = x2 - ux * L;
      const by = y2 - uy * L;
      head = `${x2},${y2} ${bx - uy * W},${by + ux * W} ${bx + uy * W},${by - ux * W}`;
      if (len > L) pts[pts.length - 1] = [x2 - ux * (L - 1), y2 - uy * (L - 1)];
    }
    const d = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
    return { d, head };
  }

  function drawChart(svg, layout, mark) {
    svg.textContent = "";
    svg.setAttribute("viewBox", `0 0 ${layout.W} ${layout.H}`);

    layout.titles.forEach((t) => svg.appendChild(textNode("fc-title", t.x, t.y, t.text)));

    const edges = node("g", null, "fc-edges");
    layout.edges.forEach((e) => {
      const { d, head } = edgeGeometry(e);
      edges.appendChild(node("path", { d }));
      if (head) edges.appendChild(node("polygon", { points: head }, "fc-head"));
    });
    svg.appendChild(edges);

    layout.dots.forEach((p) => svg.appendChild(node("circle", { cx: p[0], cy: p[1], r: 2.8 }, "fc-dot")));
    layout.labels.forEach((l) => svg.appendChild(textNode("fc-label", l.x, l.y, l.text, l.anchor)));
    layout.jumps.forEach((j) => {
      const st = lineState(j.lines, mark);
      svg.appendChild(textNode(`fc-jump${st ? ` is-${st}` : ""}`, j.x, j.y + 13, j.kind, "middle"));
    });
    layout.shapes.forEach((s) => svg.appendChild(drawShape(s, mark)));
  }

  /* ---------------- the view ---------------- */

  const clampZoom = (z) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round(z * 100) / 100));

  const view = {
    els: null,
    data: null,      // the last reply that parsed
    layout: null,
    error: null,     // { message, line } when the current code does not parse
    empty: true,
    waiting: false,
    mark: {},
    zoom: 1,
  };

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function relayout() {
    view.layout = null;
    if (!view.data || !Array.isArray(view.data.charts)) return;
    try {
      view.layout = layoutCharts(view.data.charts);
    } catch (err) {
      console.error("flowchart layout:", err);
    }
  }

  function applyZoom() {
    const { svg, zoomLabel } = view.els;
    if (!view.layout) return;
    svg.setAttribute("width", Math.round(view.layout.W * view.zoom));
    svg.setAttribute("height", Math.round(view.layout.H * view.zoom));
    zoomLabel.textContent = `${Math.round(view.zoom * 100)}%`;
  }

  function setZoom(z) {
    view.zoom = clampZoom(z);
    applyZoom();
    follow();
  }

  function fit() {
    const box = view.els.scroll;
    if (!view.layout || !box.clientWidth) return;
    setZoom(Math.min((box.clientWidth - 12) / view.layout.W, (box.clientHeight - 12) / view.layout.H, 1.5));
  }

  /* keep the box the stepper is on in view */
  function follow() {
    const { scroll: box, svg } = view.els;
    if (!view.layout || !box.clientWidth) return;
    const target = svg.querySelector(".fc-node.is-cur, .fc-jump.is-cur");
    if (!target || typeof target.getBBox !== "function") return;
    const bb = target.getBBox();
    const sr = svg.getBoundingClientRect();
    const br = box.getBoundingClientRect();
    const x = sr.left - br.left + box.scrollLeft + bb.x * view.zoom;
    const y = sr.top - br.top + box.scrollTop + bb.y * view.zoom;
    const w = bb.width * view.zoom;
    const h = bb.height * view.zoom;
    const pad = 48;
    let nx = box.scrollLeft;
    let ny = box.scrollTop;
    if (x < nx + pad || x + w > nx + box.clientWidth - pad) nx = x + w / 2 - box.clientWidth / 2;
    if (y < ny + pad || y + h > ny + box.clientHeight - pad) ny = y + h / 2 - box.clientHeight / 2;
    if (nx !== box.scrollLeft || ny !== box.scrollTop) {
      box.scrollTo({ left: Math.max(0, nx), top: Math.max(0, ny), behavior: "smooth" });
    }
  }

  function render() {
    if (!view.els) return;
    const { scroll, svg, empty, emptyText, note, tools } = view.els;
    const showChart = Boolean(view.layout) && !view.empty;

    svg.classList.toggle("hidden", !showChart);
    tools.classList.toggle("hidden", !showChart);
    scroll.classList.toggle("stale", Boolean(view.error) && showChart);
    if (showChart) {
      drawChart(svg, view.layout, view.mark);
      applyZoom();
    } else {
      svg.textContent = "";
    }

    let hint = "";
    if (view.empty) hint = "Write Python on the left and its flowchart is drawn here";
    else if (!view.layout && view.error) hint = "Fix the syntax error to draw the flowchart";
    else if (!view.layout && view.waiting) hint = "Drawing the flowchart…";
    empty.classList.toggle("hidden", !hint);
    emptyText.textContent = hint;

    const err = view.error && !view.empty ? view.error : null;
    note.classList.toggle("hidden", !err);
    note.textContent = err
      ? `${err.message}${err.line ? ` (line ${err.line})` : ""}${showChart ? " — showing the last version that parsed" : ""}`
      : "";

    if (showChart) follow();
  }

  function emptyIcon() {
    const icon = node("svg", {
      viewBox: "0 0 24 24",
      fill: "none",
      stroke: "currentColor",
      "stroke-width": 1.4,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
    });
    icon.appendChild(node("rect", { x: 8, y: 2.5, width: 8, height: 4, rx: 2 }));
    icon.appendChild(node("path", { d: "M12 6.5v3" }));
    icon.appendChild(node("path", { d: "M12 9.5l4 3-4 3-4-3z" }));
    icon.appendChild(node("path", { d: "M12 15.5v2.5" }));
    icon.appendChild(node("rect", { x: 8, y: 18, width: 8, height: 3.5, rx: 1 }));
    return icon;
  }

  function toolButton(text, title, onClick, cls) {
    const b = el("button", cls, text);
    b.type = "button";
    b.title = title;
    b.setAttribute("aria-label", title);
    b.addEventListener("click", onClick);
    return b;
  }

  function mount(root) {
    const wrap = el("div", "fc-wrap");
    const scroll = el("div", "fc-scroll");
    const svg = node("svg", { role: "img", "aria-label": "Flowchart of the code" }, "fc-svg hidden");
    scroll.appendChild(svg);

    const empty = el("div", "fc-empty");
    const emptyText = el("p");
    empty.appendChild(emptyIcon());
    empty.appendChild(emptyText);

    const note = el("div", "fc-note hidden");
    note.setAttribute("role", "status");

    const tools = el("div", "fc-tools hidden");
    const zoomLabel = toolButton("100%", "Actual size (100%)", () => setZoom(1), "fc-zoom");
    tools.appendChild(toolButton("−", "Zoom out", () => setZoom(view.zoom / 1.2)));
    tools.appendChild(zoomLabel);
    tools.appendChild(toolButton("+", "Zoom in", () => setZoom(view.zoom * 1.2)));
    tools.appendChild(toolButton("Fit", "Fit the whole chart in view", fit, "fc-fit"));

    wrap.append(scroll, empty, note, tools);
    root.textContent = "";
    root.appendChild(wrap);
    view.els = { scroll, svg, empty, emptyText, note, tools, zoomLabel };

    /* ctrl / ⌘ + wheel zooms; the wheel alone scrolls */
    scroll.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      setZoom(view.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
    }, { passive: false });

    /* drag the background to pan */
    let pan = null;
    scroll.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || e.pointerType === "touch") return;
      pan = { x: e.clientX, y: e.clientY, left: scroll.scrollLeft, top: scroll.scrollTop, id: e.pointerId };
      scroll.setPointerCapture(e.pointerId);
      scroll.classList.add("panning");
    });
    scroll.addEventListener("pointermove", (e) => {
      if (!pan || pan.id !== e.pointerId) return;
      scroll.scrollLeft = pan.left - (e.clientX - pan.x);
      scroll.scrollTop = pan.top - (e.clientY - pan.y);
    });
    const endPan = (e) => {
      if (!pan || pan.id !== e.pointerId) return;
      pan = null;
      scroll.classList.remove("panning");
    };
    scroll.addEventListener("pointerup", endPan);
    scroll.addEventListener("pointercancel", endPan);

    /* widths measured before the code font arrived are off: measure again */
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => {
        widthCache.clear();
        measureCtx = null;
        relayout();
        render();
      });
    }
    render();
  }

  /* data: a reply that parsed ({ok: true, charts}); error: {message, line} or
     null; empty / waiting: booleans; mark: {cur, prev, err, finished} */
  function update(patch) {
    if ("data" in patch) {
      view.data = patch.data;
      relayout();
    }
    ["error", "empty", "waiting", "mark"].forEach((key) => {
      if (key in patch) view[key] = patch[key];
    });
    if (!view.mark) view.mark = {};
    render();
  }

  return { mount, update, follow };
})();

// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

import { setupXR } from "./xr.js";

const $ = (id) => document.getElementById(id);
const canvas = $("keys"),
  scope = $("scope");
const letters = "AWSEDFTGYHUJKOLP;";
const codes = Array.from(letters, (ch) => (ch === ";" ? "Semicolon" : "Key" + ch));
const names = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
const name = (m) => names[m % 12] + (Math.floor(m / 12) - 1);
const dark = (m) => names[m % 12].length === 2;
const mono = "ui-monospace, 'DejaVu Sans Mono', monospace";
const cream = "#f6f1e6",
  grey = "#99aaaf",
  gold = "#f6c17c",
  sea = "#76ddcb";
const held = new Map(),
  feet = [new Map(), new Map()];
const blanks = () => new Array(25).fill(0);
let state = {
  focus: 60,
  name: "C4",
  dip: [],
  open: [],
  jack: 0,
  hammer: 0,
  touch: 0,
  impact: 0,
  taxels: blanks(),
  wire: 0,
  finger: 0,
};
let peak = { touch: 0, impact: 0, dip: 0, taxels: blanks(), hammer: 0, wire: 0 };
let socket,
  audio,
  receiver,
  analyser,
  timer,
  base = 60,
  keys = [],
  monitor = { ms: 0, gaps: 0, drops: 0 };
let live = false,
  dirty = true;
const samples = new Float32Array(2048);
const drive = () => Number($("force").value);
const pedal = (i) => Math.max(0, ...feet[i].values());
function transmit() {
  if (socket?.readyState !== WebSocket.OPEN) return;
  const keys = {};
  for (const [m, f] of held.values()) keys[m] = Math.max(keys[m] || 0, f);
  socket.send(JSON.stringify({ keys, pedals: [pedal(0), pedal(1)] }));
}
function clear() {
  held.clear();
  feet.forEach((f) => f.clear());
  transmit();
}
function setNote(id, m, force) {
  if (state.robot && m !== undefined) held.clear();
  if (m === undefined) held.delete(id);
  else held.set(id, [m, force]);
  transmit();
}
function setFoot(id, i, value) {
  if (value) feet[i].set(id, value);
  else feet[i].delete(id);
  transmit();
}
function layout(shift = 0) {
  clear();
  base = state.robot ? 60 : Math.min(96, Math.max(12, base + shift));
  const start = Math.max(21, base),
    end = state.robot ? 72 : Math.min(108, base + 24);
  $("register").textContent = name(start) + " – " + name(end);
  $("down").disabled = !!state.robot || base <= 12;
  $("up").disabled = !!state.robot || base >= 96;
  const pitches = Array.from({ length: end - start + 1 }, (_, i) => i + start);
  const whiteWidth = 1160 / pitches.filter((m) => !dark(m)).length;
  let x = 20;
  keys = pitches
    .map((m) => {
      const black = dark(m);
      const w = whiteWidth * (black ? 0.58 : 1);
      const key = { m, x: x - (black ? w / 2 : 0), w, black, label: letters[m - base] || "" };
      if (!black) x += w;
      return key;
    })
    .sort((a, b) => a.black - b.black);
  dirty = true;
}
function keyAt(x, y) {
  return keys.findLast((k) => x >= k.x && x < k.x + k.w && y > 42 && y < (k.black ? 165 : 253))?.m;
}
function rect(ctx, x, y, w, h, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}
function label(ctx, str, x, y, size, color = cream, align = "left", family = mono) {
  ctx.font = size + "px " + family;
  ctx.textAlign = align;
  ctx.fillStyle = color;
  ctx.fillText(str, x, y);
}
function gradient(ctx, y, h, ...colors) {
  const g = ctx.createLinearGradient(0, y, 0, y + h);
  colors.forEach((c, i) => g.addColorStop(i / (colors.length - 1), c));
  return g;
}
function drawKeys() {
  const ctx = canvas.getContext("2d");
  ctx.setTransform(2, 0, 0, 2, 0, 0);
  rect(ctx, 0, 0, 1200, 270, 9, gradient(ctx, 0, 270, "#514337", "#27211d", "#161719", "#30281e"));
  rect(ctx, 15, 32, 1170, 226, 4, "#0a0d0e");
  rect(ctx, 19, 38, 1162, 7, 0, "#97393b");
  label(ctx, "NEWTON    •    GRAND", 600, 24, 12, "#e4c59d", "center");
  label(ctx, live ? "●  SOLVER LIVE" : "○  STANDBY", 22, 24, 11, live ? sea : "#cdc4b9");
  label(
    ctx,
    state.robot ? "AGILE ONE SN   /   RIGHT INDEX" : "SPRING RETURN   /   88",
    1177,
    24,
    11,
    "#cdc4b9",
    "right",
  );
  for (const { m, x, w, black, label: ch } of keys) {
    const dip = Math.max(0, state.dip[m - 21] || 0);
    const down = dip > 0.55;
    const y = 44 + dip * 0.64;
    const h = black ? 110 : 195;
    const mid = x + w / 2;
    if (black) {
      ctx.shadowColor = "#0009";
      ctx.shadowBlur = down ? 3 : 12;
      ctx.shadowOffsetX = down ? 1 : 4;
      ctx.shadowOffsetY = down ? 2 : 7;
    }
    rect(ctx, x + 0.8, y, w - 1.6, h + (black ? 11 : 9) - dip * 0.55, 4, black ? "#08090b" : "#958d80");
    ctx.shadowBlur = ctx.shadowOffsetX = ctx.shadowOffsetY = 0;
    const colors = black
      ? down
        ? ["#222526", "#383531", "#916338"]
        : ["#090b0e", "#191b1d", "#303338"]
      : down
        ? ["#997944", "#e9bf80", "#ffcf86"]
        : ["#a7a299", "#e9e5db", "#faf6eb", "#e7e3d9"];
    rect(ctx, x + (black ? 3 : 1), y, w - (black ? 6 : 2), h, 4, gradient(ctx, y, h, ...colors));
    if (black) rect(ctx, x + 5, y + h - 4, w - 10, 2, 1, "#697074");
    if (ch) label(ctx, ch, mid, y + h - (black ? 17 : 37), 16, black ? cream : "#21282b", "center");
    if (!black && (m % 12 === 0 || down)) label(ctx, name(m), mid, y + h - 12, 11, "#686055", "center");
    if (down) rect(ctx, mid - 10, y + h - (black ? 41 : 63), 20, 3, 1, black ? gold : "#93591c");
  }
}
function drawScope() {
  const c = scope.getContext("2d");
  c.setTransform(2, 0, 0, 2, 0, 0);
  c.clearRect(0, 0, 1200, 224);
  for (const x of [273, 699]) rect(c, x, 20, 1, 184, 0, "#384449");
  label(c, "01    TACTILE CONTACT", 24, 30, 13, grey);
  label(c, "02    GRAND ACTION", 297, 30, 13, grey);
  label(c, "03    MICROPHONE", 723, 30, 13, grey);
  label(c, state.name, 24, 82, 37, cream, "left", "Georgia, serif");
  label(c, peak.touch.toFixed(2) + " N", 24, 113, 18, gold);
  label(c, "Peak load", 24, 134, 12, grey);
  label(c, "Drive " + (state.request || 0).toFixed(1) + " N", 24, 151, 12, grey);
  peak.taxels.forEach((v, i) => {
    const a = Math.min(1, Math.sqrt(v / (state.robot ? 2200 : 750)));
    rect(
      c,
      146 + (i % 5) * 20,
      49 + Math.floor(i / 5) * 20,
      16,
      16,
      4,
      "rgb(" + (44 + a * 205) + "," + (61 + a * 125) + "," + (66 + a * 40) + ")",
    );
  });
  label(c, "Skin compression", 24, 176, 13, grey);
  label(c, Math.round(Math.max(...peak.taxels)) + " µm", 249, 176, 14, cream, "right");
  label(
    c,
    state.fault ? "Partial tactile reading" : "5 × 5 taxels · peak hold",
    24,
    201,
    12,
    state.fault ? gold : grey,
  );
  const bars = [
    ["Key dip", Math.max(0, state.dip[state.focus - 21] || 0), peak.dip, 10.1, "mm"],
    ["Hammer", Math.max(0, state.hammer), peak.hammer, 46, "mm"],
    ["Wire load", state.impact, peak.impact, 14, "N"],
  ];
  bars.forEach(([title, v, p, scale, unit], i) => {
    const y = 63 + 39 * i;
    label(c, title, 297, y + 4, 13, cream);
    rect(c, 386, y - 5, 190, 8, 4, "#344045");
    if (v > 0) rect(c, 386, y - 5, 190 * Math.min(1, v / scale), 8, 4, i === 2 ? sea : gold);
    if (p > 0.1) rect(c, 386 + 190 * Math.min(1, p / scale), y - 8, 2, 14, 1, cream);
    label(c, p.toFixed(2) + " " + unit, 675, y + 4, 14, cream, "right");
  });
  const open = state.open.includes(state.focus - 21);
  label(c, "Damper", 297, 181, 13, grey);
  label(c, open ? "Lifted" : "Resting", 386, 181, 13, open ? sea : grey);
  label(c, "Peak values  ↑", 675, 181, 12, grey, "right");
  label(c, "Wire displacement   " + peak.wire.toFixed(0) + " µm peak", 297, 203, 12, grey);
  for (let i = 0; i < 5; i++) rect(c, 724, 50 + i * 29, 450, 1, 0, "#253034");
  for (let i = 0; i < 13; i++) rect(c, 724 + i * 37.5, 50, 1, 117, 0, "#253034");
  analyser?.getFloatTimeDomainData(samples);
  c.strokeStyle = sea;
  c.lineWidth = 1.55;
  c.beginPath();
  let power = 0;
  samples.forEach((v, i) => {
    const x = 724 + (i * 450) / samples.length,
      y = 108 - Math.max(-57, Math.min(57, v * 225));
    if (i) c.lineTo(x, y);
    else c.moveTo(x, y);
    power += v * v;
  });
  c.stroke();
  const db = 10 * Math.log10(power / samples.length);
  label(c, "42.7 ms window", 724, 201, 12, grey);
  label(c, (db < -100 ? "−∞" : db.toFixed(1)) + " dBFS", 1175, 201, 14, sea, "right");
}
function refresh(s) {
  if (s.focus !== state.focus || (s.request > 0 && !state.request)) {
    peak = { touch: 0, impact: 0, dip: 0, taxels: blanks(), hammer: 0, wire: 0 };
  }
  const change = !!state.robot !== !!s.robot;
  state = s;
  if (change && s.robot) {
    $("desk").classList.add("arm");
    $("hand").hidden = false;
    $("force").max = 5.5;
    $("guide").textContent =
      "Agile ONE SN · Hold one key at a time. Allow the arm to lift and move. Try a half second per note.";
    amount();
    layout();
  }
  if (s.jpeg) $("hand").src = "data:image/jpeg;base64," + s.jpeg;
  for (const k of ["touch", "impact", "hammer", "wire"]) peak[k] = Math.max(peak[k], Math.abs(s[k]));
  peak.dip = Math.max(peak.dip, s.peakDip);
  peak.hammer = Math.max(peak.hammer, s.peakHammer);
  peak.taxels = peak.taxels.map((v, i) => Math.max(v, s.taxels[i]));
  ["sost", "sustain"].forEach((id, i) => {
    const b = $(id);
    b.classList.toggle("on", !!s.engaged[i]);
    b.querySelector("i").style.width = Math.min(100, Math.max(0, s.pedals[i] * 100)) + "%";
    b.querySelector(".mono").textContent =
      !i && s.engaged[i] ? s.latched + " caught" : s.foot[i].toFixed(1) + " N";
    b.title = "Peak skin compression this frame " + s.footDepth[i] + " µm";
  });
  $("timing").textContent =
    (s.rtf ? s.rtf.toFixed(2) + "× compute" : "Warming up") +
    " · " +
    Math.round(monitor.ms) +
    " ms queued · " +
    monitor.gaps +
    " gaps · " +
    monitor.drops +
    " drops";
  dirty = true;
}
function draw() {
  if (dirty) {
    drawKeys();
    drawScope();
    dirty = false;
  }
  requestAnimationFrame(draw);
}
function disconnect() {
  clearInterval(timer);
  clear();
  live = false;
  dirty = true;
  socket?.close();
  socket = undefined;
  receiver?.disconnect();
  audio?.close();
  audio = analyser = receiver = undefined;
  samples.fill(0);
  $("start").textContent = "▶  Start playing";
  $("status").className = "";
  $("status").textContent = "Audio off";
  $("timing").textContent = "Disconnected";
  state.dip = [];
  state.request = 0;
  for (const id of ["sost", "sustain"]) {
    $(id).classList.remove("on");
    $(id).querySelector("i").style.width = "0%";
    $(id).querySelector(".mono").textContent = "0 N";
  }
}
async function start() {
  $("alert").textContent = "";
  $("start").disabled = true;
  try {
    audio = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    await audio.resume();
    if (audio.sampleRate !== 48000) throw Error("A 48 kHz AudioContext is required.");
    await audio.audioWorklet.addModule("/receiver.js");
    receiver = new AudioWorkletNode(audio, "grand-receiver", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    receiver.port.onmessage = ({ data }) => {
      monitor = data;
    };
    analyser = audio.createAnalyser();
    receiver.connect(analyser).connect(audio.destination);
    const ws = (socket = new WebSocket("ws://" + location.host + "/play"));
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      live = true;
      $("status").textContent = "●  Connected";
      $("status").className = "ok";
      $("start").textContent = "■  Stop audio";
      timer = setInterval(transmit, 160);
      transmit();
    };
    ws.onmessage = ({ data }) => {
      if (socket !== ws) return;
      if (typeof data === "string") refresh(JSON.parse(data));
      else receiver.port.postMessage(data, [data]);
    };
    ws.onclose = (e) => {
      if (socket !== ws) return;
      disconnect();
      $("alert").textContent = e.reason || "Lost connection to the simulation. Start again to reconnect.";
    };
  } catch (e) {
    disconnect();
    $("alert").textContent = e.message;
  } finally {
    $("start").disabled = false;
  }
}
$("start").onclick = () => {
  if (audio) disconnect();
  else start();
};
$("up").onclick = () => layout(12);
$("down").onclick = () => layout(-12);
function amount() {
  $("amount").textContent = drive().toFixed(1) + " N";
}
$("force").oninput = amount;
function key(e, pressed) {
  if (e.metaKey || e.ctrlKey || e.altKey) {
    if (pressed) return;
  }
  const id = e.code,
    i = codes.indexOf(id);
  if (i < 0 && !["Tab", "Space", "KeyZ", "KeyX", "ArrowUp", "ArrowDown", "Escape"].includes(id)) return;
  if (!live) return;
  e.preventDefault();
  if (e.repeat) return;
  if (i >= 0) {
    const m = base + i;
    if (m >= 21 && m <= (state.robot ? 72 : 108))
      setNote(id, pressed ? m : undefined, drive() * (e.shiftKey ? 0.55 : 1));
  } else if (id === "Space" || id === "Tab") setFoot(id, Number(id === "Space"), pressed ? 10 : 0);
  else if (pressed && id === "Escape") clear();
  else if (pressed && id.startsWith("Arrow")) {
    $("force").value = drive() + (id === "ArrowUp" ? 0.5 : -0.5);
    amount();
  } else if (pressed) layout(id === "KeyX" ? 12 : -12);
}
window.addEventListener("keydown", (e) => key(e, true));
window.addEventListener("keyup", (e) => key(e, false));
window.addEventListener("blur", clear);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clear();
});
function point(e) {
  if (!live || !canvas.hasPointerCapture(e.pointerId)) return;
  const r = canvas.getBoundingClientRect();
  const m = keyAt(((e.clientX - r.left) * 1200) / r.width, ((e.clientY - r.top) * 270) / r.height);
  const force = e.pointerType === "pen" ? 8 * e.pressure : drive();
  setNote(e.pointerId, m, force);
}
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  point(e);
};
canvas.onpointermove = point;
canvas.onlostpointercapture = (e) => setNote(e.pointerId);
["sost", "sustain"].forEach((id, i) => {
  $(id).onpointerdown = (e) => {
    $(id).setPointerCapture(e.pointerId);
    setFoot(e.pointerId, i, 10);
  };
  $(id).onlostpointercapture = (e) => setFoot(e.pointerId, i, 0);
});
setupXR({
  redraw: drawKeys,
  button: $("xr"),
  canvas,
  keyAt,
  setNote,
  setFoot,
  clear,
  isLive: () => live,
  error: (msg) => ($("alert").textContent = msg),
});
amount();
layout();
draw();

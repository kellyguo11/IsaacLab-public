// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

import { setupXR } from "./xr.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"),
  rail = $("rail"),
  ctx = rail.getContext("2d");
const inks = ["#85dfcc", "#f6c283"];
const notes = new Map(),
  feet = new Map(),
  aim = [null, null];
const camera = ["stage", 0, 0, 1],
  labels = "A W S E D F T G Y H U J K O L P ;".split(" ");
const bass = [48, 50, 52, 53, 55, 57, 59];
const side = (m) => Number(m >= 60);
const name = (m) =>
  ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][m % 12] + (Math.floor(m / 12) - 1);
let socket,
  audio,
  receiver,
  timer,
  projection,
  state,
  live = false,
  octave = 4,
  pressed = {},
  frame = 0;
let whites = 0;
const keys = Array.from({ length: 88 }, (_, i) => {
  const midi = i + 21,
    black = [1, 3, 6, 8, 10].includes(midi % 12);
  const center = black ? whites : whites++ + 0.5;
  return { midi, black, center, y: 0.55 + (26 - center) * 0.0235 };
});
const paintOrder = keys.toSorted((a, b) => a.black - b.black);
const message = (s) => ($("alert").textContent = s);
function transmit() {
  if (!live || socket.readyState !== WebSocket.OPEN) return;
  const hands = [null, null],
    pedals = [0, 0];
  for (const [m, f] of notes.values()) hands[side(m)] = [m, f];
  pressed = Object.fromEntries(hands.filter(Boolean));
  for (const [p, f] of feet.values()) pedals[p] = Math.max(pedals[p], f);
  socket.send(JSON.stringify({ keys: pressed, pedals, aim, camera }));
}
function setNote(source, m, f) {
  notes.delete(source);
  if (m != null && f > 0) notes.set(source, [m, Math.min(4.5, f)]);
  transmit();
}
function setFoot(source, p, f) {
  if (f) feet.set(source, [p, Math.min(10, f)]);
  else feet.delete(source);
  transmit();
}
function clear() {
  notes.clear();
  feet.clear();
  aim.fill(null);
  pressed = {};
  transmit();
}
function displayKey(m) {
  const n = bass.indexOf(m);
  if (n >= 0) return String(n + 1);
  return labels[m - 12 * (octave + 1)] || "";
}
function paint() {
  ctx.fillStyle = "#0c1117";
  ctx.fillRect(0, 0, 2600, 230);
  ctx.textAlign = "center";
  for (const { midi: m, black: b, center: c } of paintOrder) {
    const dip = Math.max(0, state?.dip[m - 21] || 0);
    const w = b ? 28 : 48,
      h = (b ? 130 : 227) - Math.min(16, dip * 1.5),
      x = c * 50 - w / 2;
    const ink = inks[side(m)],
      moving = state?.hands[side(m)].midi === m;
    ctx.fillStyle = dip > 1 ? ink : b ? "#192029" : "#efede6";
    ctx.beginPath();
    ctx.roundRect(x, 0, w, h, 4);
    ctx.fill();
    if (moving || pressed[m] || aim[side(m)] === m) {
      ctx.fillStyle = ink;
      ctx.fillRect(x + 2, h - 10, w - 4, 9);
      if (pressed[m]) {
        ctx.strokeStyle = side(m) ? "#ac611f" : "#208775";
        ctx.lineWidth = 4;
        ctx.strokeRect(x + 2, 2, w - 4, h - 4);
      }
    }
    ctx.fillStyle = b && dip <= 1 ? "#faf9f5" : "#14212b";
    ctx.font = "600 24px system-ui";
    ctx.fillText(displayKey(m), c * 50, h - 21);
    if (m === 21 || m % 12 === 0) {
      ctx.font = "21px system-ui";
      ctx.fillStyle = "#51626b";
      ctx.fillText(name(m), c * 50, 160);
    }
  }
  $("register").textContent =
    "Right   A – " +
    (octave === 7 ? "K" : ";") +
    "   ·   C" +
    octave +
    "–" +
    name(Math.min((octave + 1) * 12 + labels.length - 1, 108));
}
function keyAt(u, v) {
  if (u < 0 || u >= 1 || v < 0 || v > 1) return;
  const x = u * 52;
  return (
    (v < 0.56 && keys.find((k) => k.black && Math.abs(x - k.center) < 0.29)) ||
    keys.find((k) => !k.black && Math.abs(x - k.center) <= 0.5)
  )?.midi;
}
// Intersect the rendered camera ray with the raised black and lower white key faces.
function sceneKey(u, v) {
  if (!projection || camera[0] === "pedals") return;
  const [eye, f, up, tan] = projection;
  const d = f.map((a, i) => {
    const j = (i + 1) % 3,
      k = (i + 2) % 3;
    return a + tan * (2 * (2 * u - 1) * (f[j] * up[k] - f[k] * up[j]) + (1 - 2 * v) * up[i]);
  });
  if (d[2] >= -1e-6) return;
  for (const black of [true, false]) {
    const t = ((black ? 0.733 : 0.72) - eye[2]) / d[2];
    const x = eye[0] + t * d[0],
      y = eye[1] + t * d[1];
    if (t <= 0 || Math.abs(x - (black ? 0.479 : 0.397)) > (black ? 0.044 : 0.032)) continue;
    const k = keys.find((k) => k.black === black && Math.abs(k.y - y) < (black ? 0.0063 : 0.01175));
    if (k) return k.midi;
  }
}
const force = (soft) => (soft ? 1.9 : Number($("force").value));
const held = new Map();
const point = (el, e) => {
  const r = el.getBoundingClientRect();
  return (el === rail ? keyAt : sceneKey)((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
};
for (const el of [rail, stage]) {
  el.onpointerdown = (e) => {
    if (!live) {
      message("Select Start playing to take control of the robot.");
      return;
    }
    const m = point(el, e);
    el.setPointerCapture(e.pointerId);
    if (!m && el === stage) {
      held.set(e.pointerId, [e.clientX, e.clientY, camera[1], camera[2]]);
      return;
    }
    held.set(e.pointerId, null);
    if (m) {
      aim[side(m)] = m;
      setNote(e.pointerId, m, e.pointerType === "pen" ? e.pressure * 4.5 : force(e.shiftKey));
    }
  };
  el.onpointermove = (e) => {
    if (!live) return;
    const drag = held.get(e.pointerId);
    if (drag) {
      camera[1] = Math.max(-360, Math.min(360, drag[2] + (drag[0] - e.clientX) * 0.32));
      camera[2] = Math.max(-85, Math.min(85, drag[3] + (drag[1] - e.clientY) * 0.22));
      transmit();
      return;
    }
    const m = point(el, e);
    if (el === stage) stage.style.cursor = m ? "crosshair" : "grab";
    if (m && aim[side(m)] !== m) {
      aim[side(m)] = m;
      transmit();
    }
    if (held.has(e.pointerId))
      setNote(e.pointerId, m, e.pointerType === "pen" ? e.pressure * 4.5 : force(e.shiftKey));
  };
  el.onlostpointercapture =
    el.onpointerup =
    el.onpointercancel =
      (e) => {
        if (held.delete(e.pointerId)) setNote(e.pointerId);
      };
}
function selectView(view) {
  camera.splice(0, 4, view, 0, 0, 1);
  projection = null;
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("hint").textContent =
    view === "pedals"
      ? "Hold Tab or Space to move the ankles"
      : "Hover over a key to reach · Hold to press · Drag outside the keys to orbit";
  transmit();
}
document.querySelectorAll("nav button").forEach((b) => (b.onclick = () => selectView(b.dataset.view)));
stage.ondblclick = () => selectView(camera[0]);
stage.onwheel = (e) => {
  if (!live) return;
  e.preventDefault();
  camera[3] = Math.max(0.6, Math.min(2.5, camera[3] * Math.exp(-0.001 * e.deltaY)));
  transmit();
};
for (const [i, id] of ["sostenuto", "sustain"].entries()) {
  const b = $(id);
  b.onpointerdown = (e) => {
    b.setPointerCapture(e.pointerId);
    setFoot(e.pointerId, i, 10);
  };
  b.onlostpointercapture = b.onpointerup = b.onpointercancel = (e) => setFoot(e.pointerId, i, 0);
}
$("force").oninput = () => {
  $("level").textContent = Math.round((100 * force()) / 4.5) + "%";
};
$("force").oninput();
window.addEventListener("keydown", (e) => {
  if (!live || e.altKey || e.metaKey || e.ctrlKey) return;
  const key = e.code;
  const pedal = ["Tab", "Space"].indexOf(key);
  const letter = key === "Semicolon" ? ";" : key.replace("Key", "");
  const i = labels.indexOf(letter);
  const m = /^Digit[1-7]$/.test(key) ? bass[Number(key.at(-1)) - 1] : i >= 0 ? 12 * (octave + 1) + i : null;
  if (pedal < 0 && !m && !["KeyZ", "KeyX", "Escape"].includes(key)) return;
  e.preventDefault();
  if (e.repeat) return;
  if (pedal >= 0) setFoot(key, pedal, 10);
  else if (m && m <= 108) {
    aim[side(m)] = m;
    setNote(key, m, force(e.shiftKey));
  } else if (key === "Escape") clear();
  else if (!m) {
    octave = Math.max(4, Math.min(7, octave + (key === "KeyZ" ? -1 : 1)));
    paint();
  }
});
window.addEventListener("keyup", (e) => {
  if (notes.has(e.code)) setNote(e.code);
  if (feet.has(e.code)) setFoot(e.code, 0, 0);
});
window.addEventListener("blur", () => {
  held.clear();
  clear();
});
window.addEventListener("pagehide", () => {
  clear();
  socket?.close();
});

const peaks = [{}, {}];
function refresh(s) {
  state = s;
  if (s.jpeg) {
    const seq = ++frame;
    const image = new Image();
    image.src = "data:image/jpeg;base64," + s.jpeg;
    image
      .decode()
      .then(() => {
        if (seq === frame && live) {
          stage.src = image.src;
          projection = s.projection;
        }
      })
      .catch(() => {});
    delete s.jpeg;
  }
  for (const [i, id] of ["left", "right"].entries()) {
    const h = s.hands[i],
      el = $(id);
    el.querySelector("b").textContent = name(h.midi);
    const fields = el.querySelectorAll("output");
    fields[0].textContent = h.force.toFixed(2) + " N";
    fields[1].textContent = Math.max(0, s.dip[h.midi - 21]).toFixed(1) + " mm";
    const skin = el.querySelector("canvas").getContext("2d");
    const peak = peaks[i];
    if (peak.midi !== h.midi || !h.pressing) {
      peak.values = h.taxels;
      peak.midi = h.midi;
    } else peak.values = peak.values.map((v, j) => Math.max(v, h.taxels[j]));
    peak.values.forEach((v, j) => {
      skin.fillStyle = "#31414c";
      skin.fillRect(20 * (j % 5), 20 * Math.floor(j / 5), 17, 17);
      skin.globalAlpha = Math.min(1, v / 2300);
      skin.fillStyle = inks[i];
      skin.fillRect(20 * (j % 5), 20 * Math.floor(j / 5), 17, 17);
      skin.globalAlpha = 1;
    });
    const b = $(["sostenuto", "sustain"][i]);
    b.classList.toggle("down", !!s.engaged[i]);
    b.querySelectorAll("span")[1].textContent = s.foot[i] > 0 ? s.foot[i].toFixed(1) + " N" : "";
    b.querySelector("i").style.width = Math.min(100, Math.max(0, 100 * s.pedals[i])) + "%";
  }
  const hits = Object.keys(s.hits);
  if (hits.length)
    message(
      "Hammer contact   ·   " +
        hits.map((m) => name(+m) + "   " + s.hits[m].toFixed(2) + " N").join("     /     "),
    );
  if (s.hands.some((h) => h.fault)) message("Tactile measurement outside the sensor range");
  paint();
}
function stop(text) {
  live = false;
  clearInterval(timer);
  clear();
  socket?.close();
  socket = null;
  audio?.close();
  audio = null;
  frame++;
  $("start").textContent = "Start playing";
  $("start").classList.remove("active");
  $("status").textContent = "Paused";
  $("status").className = "";
  $("start").disabled = false;
  if (text) message(text);
}
$("start").onclick = async () => {
  if (live) {
    stop("Controls released. Select Start playing to resume.");
    return;
  }
  $("start").disabled = true;
  try {
    audio = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    await audio.resume();
    if (audio.sampleRate !== 48000) throw Error("48 kHz audio is required.");
    await audio.audioWorklet.addModule("/receiver.js");
    receiver = new AudioWorkletNode(audio, "grand-receiver", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    receiver.connect(audio.destination);
    receiver.port.onmessage = ({ data }) => {
      $("monitor").textContent =
        "48 kHz stereo   ·   " + Math.round(data.ms) + " ms buffered   ·   " + data.gaps + " gaps";
    };
    const ws = (socket = new WebSocket("ws://" + location.host + "/play"));
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      live = true;
      $("status").textContent = "●  Live";
      $("status").className = "live";
      $("start").textContent = "Stop playing";
      $("start").disabled = false;
      $("start").classList.add("active");
      timer = setInterval(transmit, 150);
      transmit();
      message("Hold a key until the fingertip reaches it. The dots show peak compression during the press.");
    };
    ws.onmessage = ({ data }) => {
      if (socket !== ws) return;
      if (typeof data === "string") refresh(JSON.parse(data));
      else receiver.port.postMessage(data, [data]);
    };
    ws.onclose = (e) => {
      if (ws === socket)
        stop(e.code === 1013 ? "Another player has control." : "Disconnected from the simulator.");
    };
  } catch (e) {
    stop(e.message);
  }
};
paint();
const panel = document.createElement("canvas");
panel.width = 1600;
panel.height = 1000;
const xr = panel.getContext("2d");
setupXR({
  button: $("xr"),
  canvas: panel,
  keyAt: (x, y) => (y >= 216 ? keyAt(x / 1200, (y - 216) / 54) : sceneKey(x / 1200, y / 216)),
  aimAt: (m) => {
    if (m && aim[side(m)] !== m) {
      aim[side(m)] = m;
      transmit();
    }
  },
  setNote: (source, m, f) => setNote(source, m, (f * 4.5) / 8),
  setFoot,
  clear,
  isLive: () => live,
  error: message,
  redraw: () => {
    xr.drawImage(stage, 0, 0, 1600, 800);
    xr.drawImage(rail, 0, 800, 1600, 200);
  },
});

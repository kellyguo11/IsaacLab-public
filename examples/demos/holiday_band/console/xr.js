// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Same instrument surface as the desktop view, centered in local tracking space.
const width = 1.45,
  height = (width * 270) / 1200,
  centerY = -0.2,
  plane = -1.05;
export function hit(matrix, panelHeight = height) {
  if (matrix[10] < 1e-5) return null;
  const t = (matrix[14] - plane) / matrix[10];
  if (t <= 0) return null;
  const u = 0.5 + (matrix[12] - t * matrix[8]) / width;
  const v = 0.5 - (matrix[13] - t * matrix[9] - centerY) / panelHeight;
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  return [u * 1200, v * 270];
}

function display(gl, panelHeight) {
  const program = gl.createProgram();
  const attach = (type, src) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  };
  attach(
    gl.VERTEX_SHADER,
    `attribute vec2 uv;
        varying vec2 tex;
        uniform mat4 projection, view;
        uniform vec4 dims;
        void main() {
            tex = uv;
            gl_Position = projection * view * vec4((uv.x-.5)*dims.x, (.5-uv.y)*dims.y+dims.z, dims.w, 1.);
        }`,
  );
  attach(
    gl.FRAGMENT_SHADER,
    `precision mediump float;
        varying vec2 tex;
        uniform sampler2D keys;
        void main() { gl_FragColor = texture2D(keys,tex); }`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 0, 1, 1, 0, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, "uv");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.uniform4f(gl.getUniformLocation(program, "dims"), width, panelHeight, centerY, plane);
  const proj = gl.getUniformLocation(program, "projection"),
    view = gl.getUniformLocation(program, "view");
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return (layer, pose, surface) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.clearColor(0.032, 0.042, 0.055, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, surface);
    for (const eye of pose.views) {
      const p = layer.getViewport(eye);
      gl.viewport(p.x, p.y, p.width, p.height);
      gl.uniformMatrix4fv(proj, false, eye.projectionMatrix);
      gl.uniformMatrix4fv(view, false, eye.transform.inverse.matrix);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  };
}

export async function setupXR({ button, canvas, keyAt, aimAt, setNote, setFoot, clear, isLive, error, redraw }) {
  if (!navigator.xr || !(await navigator.xr.isSessionSupported("immersive-vr").catch(() => false))) return;
  button.hidden = false;
  button.style.display = "flex";
  button.onclick = async () => {
    if (!isLive()) {
      error("Select Start playing before entering XR.");
      return;
    }
    let session;
    try {
      session = await navigator.xr.requestSession("immersive-vr");
      session.addEventListener("end", clear);
      const space = await session.requestReferenceSpace("local");
      const gl = document.createElement("canvas").getContext("webgl", { xrCompatible: true });
      const layer = new XRWebGLLayer(session, gl);
      session.updateRenderState({ baseLayer: layer });
      const panelHeight = (width * canvas.height) / canvas.width;
      const render = display(gl, panelHeight);
      const surface = document.createElement("canvas");
      surface.width = canvas.width;
      surface.height = canvas.height;
      const ctx = surface.getContext("2d");
      const previous = new Map();
      const release = (source) => {
        setNote(source);
        setFoot(source, Number(source.handedness !== "left"), 0);
        previous.delete(source);
      };
      session.addEventListener("inputsourceschange", (e) => e.removed.forEach(release));
      const frame = (_, xr) => {
        session.requestAnimationFrame(frame);
        const pose = xr.getViewerPose(space);
        if (!pose) {
          previous.forEach((_, source) => release(source));
          return;
        }
        redraw();
        ctx.drawImage(canvas, 0, 0);
        for (const source of session.inputSources) {
          const ray = xr.getPose(source.targetRaySpace, space);
          if (!ray || !source.gamepad) {
            if (previous.has(source)) release(source);
            continue;
          }
          const xy = hit(ray.transform.matrix, panelHeight);
          const right = Number(source.handedness !== "left");
          const [trigger, grip] = source.gamepad.buttons;
          const force = Math.round(80 * (trigger?.value || 0)) / 10;
          const foot = Math.round(120 * (grip?.value || 0)) / 10;
          const target = xy ? keyAt(...xy) : undefined;
          aimAt?.(target);
          const m = force > 0 ? target : undefined;
          const [old, load, pedal] = previous.get(source) || [];
          if (m !== old || load !== force) setNote(source, m, force);
          if (pedal !== foot) setFoot(source, right, foot);
          previous.set(source, [m, force, foot]);
          if (!xy) continue;
          ctx.beginPath();
          ctx.arc((xy[0] * canvas.width) / 1200, (xy[1] * canvas.height) / 270, 10 + force * 1.6, 0, Math.PI * 2);
          ctx.fillStyle = right ? "#dd762c" : "#2b9f93";
          ctx.fill();
          ctx.lineWidth = 3;
          ctx.strokeStyle = "white";
          ctx.stroke();
        }
        render(layer, pose, surface);
      };
      session.requestAnimationFrame(frame);
    } catch (e) {
      if (session) await session.end();
      error(e.message);
    }
  };
}

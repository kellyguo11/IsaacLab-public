// Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

// Stereo PCM only. No control messages, pitch table or sound generation in the browser.
class Receiver extends AudioWorkletProcessor {
  constructor() {
    super();
    this.left = new Float32Array(8192);
    this.right = new Float32Array(8192);
    this.read = this.write = this.gaps = this.drops = 0;
    this.ready = false;
    this.prebuffer = 1920;
    this.port.onmessage = ({ data }) => {
      const samples = new Float32Array(data);
      for (let j = 0; j < samples.length; j += 2) {
        const i = this.write++ & 8191;
        this.left[i] = samples[j];
        this.right[i] = samples[j + 1];
      }
      if (this.write - this.read > 4800) {
        this.read = this.write - this.prebuffer;
        this.drops++;
      }
    };
  }

  process(_, outputs) {
    const [left, right] = outputs[0];
    if (!this.ready && this.write - this.read >= this.prebuffer) this.ready = true;
    if (this.ready && this.write - this.read < left.length) {
      this.ready = false;
      this.prebuffer = Math.min(2880, this.prebuffer + 480);
      this.gaps++;
    }
    if (this.ready) {
      for (let j = 0; j < left.length; j++) {
        const i = this.read++ & 8191;
        left[j] = this.left[i];
        right[j] = this.right[i];
      }
    }
    if (currentFrame % 16384 === 0) {
      this.port.postMessage({ gaps: this.gaps, drops: this.drops, ms: (this.write - this.read) / 48 });
    }
    return true;
  }
}
registerProcessor("grand-receiver", Receiver);

#version 450
precision mediump int;
precision highp float;
// Snapdragon Game Super Resolution 1 (SGSR1, RGBA mode) direct-to-color-attachment fragment pass.
// Eliminates the intermediate RGBA16F scratch image, compute->transfer barrier, and full-screen blit
// on color-attachment-capable targets (e.g. B10G11R11 on DK Bananza & OoT, RGBA16F, RGBA8).
// MODE specialization constant (constant_id = 0):
//   0: linear HDR input -> sqrt perceptual SGSR 1 -> squared linear HDR output
//   1: perceptual/encoded input -> SGSR 1 -> encoded output
//   2: sqrt-encoded input -> SGSR 1 -> signed-square linear HDR output (OoT)
//
// Copyright (c) 2023-2025, Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without
//    specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
// OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
layout(constant_id = 0) const uint MODE = 0u;
layout(set = 0, binding = 0) uniform sampler2D src;
layout(push_constant) uniform PC { highp float u0, v0, uw, vh; } pc;
layout(location = 0) in highp vec2 in_uv;
layout(location = 0) out mediump vec4 outColor;

const mediump float EdgeThreshold = 8.0 / 255.0;
const mediump float EdgeSharpness = 2.0;

mediump float fastLanczos2(mediump float x) {
    mediump float wA = x - 4.0;
    mediump float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}
mediump vec2 weightY(mediump float dx, mediump float dy, mediump float c, mediump float std) {
    mediump float x = (dx * dx + dy * dy) * 0.55 + clamp(abs(c) * std, 0.0, 1.0);
    mediump float w = fastLanczos2(x);
    return vec2(w, w * c);
}
mediump float toP1(mediump float x) { return MODE == 0u ? sqrt(max(x, 0.0)) : x; }
mediump vec2  toP2(mediump vec2 v)  { return MODE == 0u ? sqrt(max(v, vec2(0.0))) : v; }
mediump vec4  toP4(mediump vec4 v)  { return MODE == 0u ? sqrt(max(v, vec4(0.0))) : v; }

void main() {
    highp vec2 uv = vec2(pc.u0, pc.v0) + in_uv * vec2(pc.uw, pc.vh);
    highp vec2 isz = vec2(textureSize(src, 0));
    highp vec2 texel = 1.0 / isz;
    mediump vec4 raw = textureLod(src, uv, 0.0);
    highp vec2 imgCoord = uv * isz + vec2(-0.5, 0.5);
    highp vec2 imgCoordPixel = floor(imgCoord);
    highp vec2 coord = imgCoordPixel * texel;
    mediump vec2 pl = imgCoord - imgCoordPixel;
    mediump vec4 leftRaw = textureGather(src, coord, 1);
    mediump float cy = toP1(raw.g);
    mediump vec2 leftYZ = toP2(leftRaw.yz);
    mediump float edgeVote = abs(leftYZ.y - leftYZ.x) + abs(cy - leftYZ.x) + abs(cy - leftYZ.y);
    mediump vec3 out_rgb;
    if (edgeVote <= EdgeThreshold) {
        out_rgb = MODE == 2u ? (raw.rgb * abs(raw.rgb)) : raw.rgb;
    } else {
        coord.x += texel.x;
        mediump vec4 right = toP4(textureGather(src, coord + vec2(texel.x, 0.0), 1));
        mediump vec4 upDown;
        upDown.xy = toP2(textureGather(src, coord + vec2(0.0, -texel.y), 1).wz);
        upDown.zw = toP2(textureGather(src, coord + vec2(0.0, texel.y), 1).yx);
        mediump vec4 left = vec4(toP1(leftRaw.x), leftYZ.x, leftYZ.y, toP1(leftRaw.w));
        mediump float mean = (left.y + left.z + right.x + right.w) * 0.25;
        left -= vec4(mean); right -= vec4(mean); upDown -= vec4(mean);
        mediump float cw = cy - mean;
        mediump float sum = abs(left.x) + abs(left.y) + abs(left.z) + abs(left.w)
                          + abs(right.x) + abs(right.y) + abs(right.z) + abs(right.w)
                          + abs(upDown.x) + abs(upDown.y) + abs(upDown.z) + abs(upDown.w);
        mediump float std = 2.181818 / max(sum, 1e-4);
        mediump vec2 aWY = weightY(pl.x, pl.y + 1.0, upDown.x, std);
        aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, std);
        aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, std);
        aWY += weightY(pl.x, pl.y - 2.0, upDown.w, std);
        aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, std);
        aWY += weightY(pl.x, pl.y - 1.0, left.y, std);
        aWY += weightY(pl.x, pl.y, left.z, std);
        aWY += weightY(pl.x + 1.0, pl.y, left.w, std);
        aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, std);
        aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, std);
        aWY += weightY(pl.x - 2.0, pl.y, right.z, std);
        aWY += weightY(pl.x - 1.0, pl.y, right.w, std);
        mediump float finalY = aWY.y / aWY.x;
        mediump float maxY = max(max(left.y, left.z), max(right.x, right.w));
        mediump float minY = min(min(left.y, left.z), min(right.x, right.w));
        finalY = clamp(EdgeSharpness * finalY, minY, maxY);
        mediump float deltaY = clamp(finalY - cw, -23.0 / 255.0, 23.0 / 255.0);
        mediump vec3 c = vec3(toP1(raw.r), cy, toP1(raw.b));
        c = max(c + vec3(deltaY), vec3(0.0));
        out_rgb = MODE == 0u ? (c * c) : (MODE == 2u ? (c * abs(c)) : c);
    }
    outColor = vec4(out_rgb, MODE == 2u ? 1.0 : raw.a);
}

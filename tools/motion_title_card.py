#!/usr/bin/env python3
"""
motion_title_card.py — Commercial kinetic title & end-card compositor.

Ports pure Canvas 2D timing/easing specs from Motion Prompt (MIT License):
// Motion Prompt #001-024 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#001
// Motion Prompt #005 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#005
// Motion Prompt #022 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#022
// Motion Prompt #024 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#024

Renders transparent RGBA frames in headless Chromium Canvas 2D (zero desktop
focus impact) and composites onto any MP4 via FFmpeg with exact A/V sync.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  canvas { display: block; background: transparent; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<script>
// Motion Prompt #001-024 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#001
// Motion Prompt #005 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#005
// Motion Prompt #022 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#022
// Motion Prompt #024 · MIT License (c) 2026 Shohei Ohtaki · https://showheyohtaki.github.io/motion-prompt/#024

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, x) => a + (b - a) * x;
const P = (t, a, b) => clamp((t - a) / (b - a));
const eIO = x => x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
const eIOs = x => x < .5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
const eOut = x => 1 - Math.pow(1 - x, 3);
const eOut5 = x => 1 - Math.pow(1 - x, 5);
const eIn = x => x * x * x;
const backIn = (x, s = 1.70158) => (s + 1) * x * x * x - s * x * x;

// Smooth C-infinity Fast -> Slow Drift (NEVER 0 px/s!) -> Fast curve over p in [0, 1]
// Derivative dp/dt = c + (1 - c) * 3 * (2p - 1)^2 * 4 -> strictly >= c > 0 everywhere!
function fastDriftFast(p, minSlope = 0.22) {
  const s = clamp(p, 0, 1);
  const q = 2 * s - 1; // [-1, 1]
  const pos = 0.5 + 0.5 * (minSlope * q + (1 - minSlope) * q * q * q);
  const vel = minSlope + 3 * (1 - minSlope) * q * q; // min = minSlope at s=0.5, max = 3-2*minSlope at ends
  return { pos, vel };
}

function rr(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function star(k, x, y, R, rot = 0, inner = 0.22, n = 4) {
  k.beginPath();
  for (let i = 0; i < n * 2; i++) {
    const r = i % 2 ? R * inner : R;
    const a = rot - Math.PI / 2 + i * Math.PI / n;
    const px = x + Math.cos(a) * r;
    const py = y + Math.sin(a) * r;
    i ? k.lineTo(px, py) : k.moveTo(px, py);
  }
  k.closePath();
}

function fitFontSize(k, text, maxW, startPx, minPx, weight, family) {
  let px = startPx;
  while (px > minPx) {
    k.font = `${weight} ${px}px ${family}`;
    if (k.measureText(text).width <= maxW) break;
    px -= 2;
  }
  return px;
}

const FONT_STACK = '"Noto Sans", "Noto Sans CJK TC", "Liberation Sans", sans-serif';

function drawScrim(k, w, h, alpha, mode) {
  if (alpha <= 0.002) return;
  k.save();
  if (mode === 'bottom') {
    const g = k.createLinearGradient(0, h * 0.42, 0, h);
    g.addColorStop(0, 'rgba(10, 12, 16, 0)');
    g.addColorStop(0.55, `rgba(10, 12, 16, ${0.42 * alpha})`);
    g.addColorStop(1, `rgba(10, 12, 16, ${0.78 * alpha})`);
    k.fillStyle = g;
    k.fillRect(0, h * 0.42, w, h * 0.58);
  } else if (mode === 'top') {
    const g = k.createLinearGradient(0, 0, 0, h * 0.56);
    g.addColorStop(0, `rgba(10, 12, 16, ${0.72 * alpha})`);
    g.addColorStop(0.55, `rgba(10, 12, 16, ${0.38 * alpha})`);
    g.addColorStop(1, 'rgba(10, 12, 16, 0)');
    k.fillStyle = g;
    k.fillRect(0, 0, w, h * 0.56);
  } else if (mode === 'center') {
    const g = k.createRadialGradient(w * 0.5, h * 0.5, h * 0.08, w * 0.5, h * 0.5, w * 0.62);
    g.addColorStop(0, `rgba(10, 12, 18, ${0.56 * alpha})`);
    g.addColorStop(0.65, `rgba(10, 12, 18, ${0.34 * alpha})`);
    g.addColorStop(1, `rgba(10, 12, 18, ${0.14 * alpha})`);
    k.fillStyle = g;
    k.fillRect(0, 0, w, h);
  }
  k.restore();
}

function renderMaskReveal(k, w, h, u, cfg) {
  // Port of Motion Prompt #005 (Mask reveal) + #022 (Light sweep on CTA pill)
  const dur = cfg.duration;
  const doExit = !cfg.hold_end;
  const exitStart = Math.max(1.85, dur - 0.65);
  const exitEnd = Math.max(exitStart + 0.35, dur - 0.15);

  const scrimIn = eOut(P(u, 0.0, 0.45));
  const scrimOut = doExit ? (1 - eIn(P(u, exitStart + 0.15, exitEnd))) : 1;
  drawScrim(k, w, h, scrimIn * scrimOut * cfg.scrim, cfg.position);

  const cx = w * 0.5;
  const ly = cfg.position === 'top' ? h * 0.27 : (cfg.position === 'center' ? h * 0.53 : h * 0.77);
  const scale = h / 720;

  // Divider line (#005: cubic ease-in-out 0.10-0.50s)
  const lgIn = eIO(P(u, 0.10, 0.50));
  const lgOut = doExit ? (1 - eIO(P(u, exitStart + 0.25, exitEnd))) : 1;
  const lg = lgIn * lgOut;

  const headPx = fitFontSize(k, cfg.headline, w * 0.82, Math.round(58 * scale), Math.round(28 * scale), 800, FONT_STACK);
  k.font = `800 ${headPx}px ${FONT_STACK}`;
  const headW = k.measureText(cfg.headline).width;

  const subPx = fitFontSize(k, cfg.subline, w * 0.70, Math.round(26 * scale), Math.round(16 * scale), 700, FONT_STACK);
  k.font = `700 ${subPx}px ${FONT_STACK}`;
  const subW = k.measureText(cfg.subline).width;

  const lineMaxW = Math.min(w * 0.68, Math.max(headW * 0.84, subW + 120 * scale, 340 * scale));
  const lineH = Math.max(3, Math.round(4.5 * scale));

  // Alive breathing drift during hold (never dead-stop at 0 px/s like stiff PPT)
  const holdDrift = u > 0.85 ? (u - 0.85) : 0;
  const breathY = cfg.alive_drift ? (-5.5 * scale * holdDrift) : 0;
  const breathScale = cfg.alive_drift ? (1 + 0.012 * Math.min(holdDrift, 2.5)) : 1;

  k.save();
  k.translate(cx, ly + breathY);
  k.scale(breathScale, breathScale);
  k.translate(-cx, -ly);

  // Top headline (#005: clipped above line, quintic ease-out 0.35-1.00s)
  const upEnter = (1 - eOut5(P(u, 0.35, 1.00))) * (headPx * 1.45);
  const upExit = doExit ? backIn(P(u, exitStart, exitStart + 0.35), 1.2) * -(headPx * 1.65) : 0;
  const upOffset = upEnter + upExit;

  k.save();
  k.beginPath();
  k.rect(0, ly - headPx * 1.65, w, headPx * 1.65 - 6 * scale);
  k.clip();
  k.font = `800 ${headPx}px ${FONT_STACK}`;
  k.textAlign = 'center';
  k.textBaseline = 'alphabetic';
  k.shadowColor = 'rgba(0, 0, 0, 0.52)';
  k.shadowBlur = 18 * scale;
  k.shadowOffsetY = 4 * scale;
  k.fillStyle = '#FFFFFF';
  k.fillText(cfg.headline, cx, ly - 18 * scale + upOffset);
  k.restore();

  // Bottom CTA pill or subline (#005 clip below line + #022 Light sweep)
  if (cfg.subline) {
    const pillPadX = 28 * scale;
    const pillH = Math.round(subPx * 1.72);
    const pillW = Math.round(subW + pillPadX * 2);
    const pillX = cx - pillW / 2;
    const pillBaseY = ly + 18 * scale;

    const dnEnter = (1 - eOut5(P(u, 0.55, 1.15))) * -(pillH + 26 * scale);
    const dnExit = doExit ? eIn(P(u, exitStart + 0.05, exitStart + 0.35)) * (pillH + 34 * scale) : 0;
    const pillY = pillBaseY + dnEnter + dnExit;

    k.save();
    k.beginPath();
    k.rect(0, ly + 6 * scale, w, pillH + 46 * scale);
    k.clip();

    // Pill shadow + fill
    k.save();
    k.shadowColor = 'rgba(0, 0, 0, 0.36)';
    k.shadowBlur = 14 * scale;
    k.shadowOffsetY = 5 * scale;
    const pg = k.createLinearGradient(pillX, pillY, pillX + pillW, pillY + pillH);
    pg.addColorStop(0, cfg.accent);
    pg.addColorStop(1, cfg.accent2);
    k.fillStyle = pg;
    rr(k, pillX, pillY, pillW, pillH, pillH / 2);
    k.fill();
    k.restore();

    // #022 Light sweep across the pill (1.15-2.15s, quadratic ease-in-out eIOs, 0.42 rad angle)
    const sweepP = eIOs(P(u, 1.15, 2.15));
    if (u >= 1.15 && u <= 2.20) {
      k.save();
      rr(k, pillX, pillY, pillW, pillH, pillH / 2);
      k.clip();
      const sx = lerp(pillX - 110 * scale, pillX + pillW + 110 * scale, sweepP);
      k.translate(sx, pillY + pillH / 2);
      k.rotate(0.42);
      const bandW = 92 * scale;
      const sg = k.createLinearGradient(-bandW / 2, 0, bandW / 2, 0);
      sg.addColorStop(0, 'rgba(255,255,255,0)');
      sg.addColorStop(0.5, 'rgba(255,255,255,0.68)');
      sg.addColorStop(1, 'rgba(255,255,255,0)');
      k.fillStyle = sg;
      k.fillRect(-bandW / 2, -pillH * 1.4, bandW, pillH * 2.8);
      // Secondary thin 10px highlight band (#022 spec)
      k.fillStyle = 'rgba(255,255,255,0.45)';
      k.fillRect(bandW * 0.56, -pillH * 1.4, 10 * scale, pillH * 2.8);
      k.restore();
    }

    // Pill label
    k.font = `700 ${subPx}px ${FONT_STACK}`;
    k.textAlign = 'center';
    k.textBaseline = 'middle';
    k.fillStyle = '#FFFFFF';
    k.fillText(cfg.subline, cx, pillY + pillH / 2 + 1 * scale);

    // #022 Four-point sparkle at pill top-right exit (2.02-2.62s)
    const tt = u - 2.02;
    if (tt > 0 && tt < 0.60) {
      const q = tt / 0.60;
      const sc = Math.sin(Math.PI * q) * (1 + 0.2 * (1 - q));
      k.save();
      k.translate(pillX + pillW - 10 * scale, pillY + 4 * scale);
      k.rotate(q * 0.9);
      k.fillStyle = '#FFFFFF';
      star(k, 0, 0, 18 * scale * sc, 0, 0.22, 4);
      k.fill();
      k.restore();
    }

    k.restore();
  }

  // Divider line drawn on top of mask edge (#005)
  if (lg > 0.004) {
    const curW = lineMaxW * lg;
    k.save();
    k.shadowColor = cfg.accent;
    k.shadowBlur = 10 * scale;
    const lgGrad = k.createLinearGradient(cx - curW / 2, ly, cx + curW / 2, ly);
    lgGrad.addColorStop(0, cfg.accent);
    lgGrad.addColorStop(0.5, '#FFFFFF');
    lgGrad.addColorStop(1, cfg.accent2);
    k.fillStyle = lgGrad;
    rr(k, cx - curW / 2, ly - lineH / 2, curW, lineH, lineH / 2);
    k.fill();
    k.restore();
  }
  k.restore(); // end alive breathing drift transform
}

function renderImpactSlam(k, w, h, u, cfg) {
  // Port of Motion Prompt #024 (Impact shake) + #022 (Light sweep)
  const scale = h / 720;
  const dur = cfg.duration;
  const doExit = !cfg.hold_end;
  const exitStart = Math.max(1.65, dur - 0.55);
  const exitEnd = Math.max(exitStart + 0.30, dur - 0.10);
  const exitP = doExit ? eIn(P(u, exitStart, exitEnd)) : 0;
  const exitAlpha = 1 - exitP;

  const tI = 0.42;
  const tau = u - tI;
  const scrimIn = eOut(P(u, 0.0, 0.35));
  const scrimOut = doExit ? (1 - eIn(P(u, exitStart + 0.08, exitEnd))) : 1;
  drawScrim(k, w, h, scrimIn * scrimOut * cfg.scrim, 'center');
  if (exitAlpha <= 0.002) return;

  // Frame impact shake (#024: 1.1s decaying oscillation)
  let dx = 0, dy = 0, rot = 0;
  if (tau > 0 && tau < 1.1) {
    const e = Math.exp(-5 * tau);
    const ph = 2 * Math.PI * 5 * tau;
    dx = 16 * scale * e * Math.sin(ph);
    dy = 12 * scale * e * Math.cos(ph * 1.3);
    rot = 0.018 * e * Math.sin(ph + 0.6);
  }

  // Alive subtle breathing drift after impact settles (never rigid zero-velocity freeze)
  const postSettle = Math.max(0, tau - 0.35);
  const aliveDy = cfg.alive_drift ? (-4.5 * scale * postSettle) : 0;
  const aliveSc = cfg.alive_drift ? (1 + 0.011 * Math.min(postSettle, 2.5)) : 1;
  const exitDy = doExit ? (-38 * scale * exitP) : 0;
  const exitSc = doExit ? (1 - 0.06 * exitP) : 1;

  k.save();
  k.globalAlpha = exitAlpha;
  k.translate(w / 2 + dx, h / 2 + dy + aliveDy + exitDy);
  k.scale(aliveSc * exitSc, aliveSc * exitSc);
  k.rotate(rot);
  k.translate(-w / 2, -h / 2);

  const headPx = fitFontSize(k, cfg.headline, w * 0.74, Math.round(72 * scale), Math.round(32 * scale), 900, FONT_STACK);
  k.font = `900 ${headPx}px ${FONT_STACK}`;
  const sw = Math.min(w * 0.84, k.measureText(cfg.headline).width + 104 * scale);
  const sh = Math.round(headPx * 1.48);
  const floorY = cfg.position === 'top' ? h * 0.25 : (cfg.position === 'bottom' ? h * 0.86 : h * 0.54);

  // Fall 0.12-0.42s cubic ease-in (#024)
  const y = u < 0.12
    ? -sh - 40
    : u < tI
      ? lerp(-sh - 40, floorY - sh, eIn(P(u, 0.12, tI)))
      : floorY - sh;

  // Impact speed lines & dust puffs (#024: 0.55s)
  if (tau > 0 && tau < 0.55) {
    const q = eOut(tau / 0.55);
    k.save();
    k.strokeStyle = 'rgba(255,255,255,0.92)';
    k.lineCap = 'round';
    k.lineWidth = Math.max(1, 7 * scale * (1 - q));
    for (let i = 0; i < 6; i++) {
      const s = i % 2 ? 1 : -1;
      const j = Math.floor(i / 2);
      const a = -0.14 - j * 0.34;
      const r0 = sw * 0.48 + 44 * scale * q;
      const r1 = r0 + 40 * scale;
      k.beginPath();
      k.moveTo(w / 2 + s * Math.cos(a) * r0, floorY - 4 * scale + Math.sin(a) * r0);
      k.lineTo(w / 2 + s * Math.cos(a) * r1, floorY - 4 * scale + Math.sin(a) * r1);
      if (q < 0.96) k.stroke();
    }
    k.fillStyle = `rgba(255,255,255,${0.55 * (1 - q)})`;
    for (let i = 0; i < 6; i++) {
      const s = i % 2 ? 1 : -1;
      const d = sw * 0.42 + q * (64 + i * 16) * scale;
      k.beginPath();
      k.arc(w / 2 + s * d, floorY - 8 * scale - q * (8 + i * 4) * scale, (10 + q * 8 - i) * scale, 0, Math.PI * 2);
      k.fill();
    }
    k.restore();
  }

  // Squash & stretch anchored at base (#024: 22% squash for 0.30s, 1.12x stretch while falling)
  const sq = (tau > 0 && tau < 0.30)
    ? 1 - 0.22 * Math.sin((tau / 0.30) * Math.PI)
    : (u < tI && u > 0.12 ? 1.12 : 1);

  k.save();
  k.translate(w / 2, y + sh);
  k.scale(2 - sq, sq);
  k.shadowColor = 'rgba(0,0,0,0.45)';
  k.shadowBlur = 24 * scale;
  k.shadowOffsetY = 8 * scale;
  const g = k.createLinearGradient(-sw / 2, -sh, sw / 2, 0);
  g.addColorStop(0, cfg.accent);
  g.addColorStop(1, cfg.accent2);
  k.fillStyle = g;
  rr(k, -sw / 2, -sh, sw, sh, 20 * scale);
  k.fill();
  k.shadowColor = 'transparent';

  // #022 Light sweep across slab (0.95-1.75s)
  if (u >= 0.95 && u <= 1.80) {
    k.save();
    rr(k, -sw / 2, -sh, sw, sh, 20 * scale);
    k.clip();
    const sp = eIOs(P(u, 0.95, 1.75));
    const sx = lerp(-sw / 2 - 120 * scale, sw / 2 + 120 * scale, sp);
    k.translate(sx, -sh / 2);
    k.rotate(0.42);
    const sg = k.createLinearGradient(-60 * scale, 0, 60 * scale, 0);
    sg.addColorStop(0, 'rgba(255,255,255,0)');
    sg.addColorStop(0.5, 'rgba(255,255,255,0.65)');
    sg.addColorStop(1, 'rgba(255,255,255,0)');
    k.fillStyle = sg;
    k.fillRect(-60 * scale, -sh, 120 * scale, sh * 2);
    k.restore();
  }

  k.font = `900 ${headPx}px ${FONT_STACK}`;
  k.textAlign = 'center';
  k.textBaseline = 'middle';
  k.fillStyle = '#FFFFFF';
  k.fillText(cfg.headline, 0, -sh / 2 + 2 * scale);
  k.restore();

  // Subline rises smoothly after impact
  if (cfg.subline && u > 0.55) {
    const subPx = fitFontSize(k, cfg.subline, w * 0.78, Math.round(30 * scale), Math.round(18 * scale), 700, FONT_STACK);
    const pSub = eOut5(P(u, 0.58, 1.15));
    k.save();
    k.globalAlpha = pSub;
    k.font = `700 ${subPx}px ${FONT_STACK}`;
    k.textAlign = 'center';
    k.textBaseline = 'alphabetic';
    k.shadowColor = 'rgba(0,0,0,0.65)';
    k.shadowBlur = 12 * scale;
    k.fillStyle = '#FFFFFF';
    k.fillText(cfg.subline, w / 2, floorY + 52 * scale + (1 - pSub) * 26 * scale);
    k.restore();
  }

  k.restore();
}

function renderLowerThird(k, w, h, u, cfg) {
  // Editorial lower-third using #005 Mask reveal mechanics
  const scale = h / 720;
  const dur = cfg.duration;
  const doExit = !cfg.hold_end;
  const exitStart = Math.max(1.85, dur - 0.55);
  const exitEnd = Math.max(exitStart + 0.35, dur - 0.10);

  const bx = Math.round(64 * scale);
  const by = Math.round(h * 0.78);
  const barH = Math.round(92 * scale);
  const barW = Math.round(6 * scale);

  const barG = eIO(P(u, 0.05, 0.40)) * (doExit ? (1 - eIO(P(u, exitStart + 0.20, exitEnd))) : 1);
  const headPx = fitFontSize(k, cfg.headline, w * 0.65, Math.round(40 * scale), Math.round(22 * scale), 800, FONT_STACK);
  const subPx = fitFontSize(k, cfg.subline, w * 0.65, Math.round(22 * scale), Math.round(14 * scale), 600, FONT_STACK);

  k.font = `800 ${headPx}px ${FONT_STACK}`;
  const tw = Math.max(k.measureText(cfg.headline).width, 220 * scale);
  k.font = `600 ${subPx}px ${FONT_STACK}`;
  const sw = cfg.subline ? k.measureText(cfg.subline).width : 0;
  const boxW = Math.max(tw, sw) + 44 * scale;

  const slideIn = 1 - eOut5(P(u, 0.25, 0.85));
  const slideOut = doExit ? eIn(P(u, exitStart, exitStart + 0.30)) : 0;
  const shift = -(slideIn + slideOut) * (boxW + 30 * scale);

  // Clipped frosted backdrop + text sliding out from vertical bar
  k.save();
  k.beginPath();
  k.rect(bx + barW, by - 12 * scale, boxW + 20 * scale, barH + 24 * scale);
  k.clip();

  k.fillStyle = 'rgba(12, 16, 26, 0.68)';
  rr(k, bx + barW + shift, by, boxW, barH, [0, 12 * scale, 12 * scale, 0]);
  k.fill();

  k.font = `800 ${headPx}px ${FONT_STACK}`;
  k.textAlign = 'left';
  k.textBaseline = 'alphabetic';
  k.fillStyle = '#FFFFFF';
  k.fillText(cfg.headline, bx + barW + 20 * scale + shift, by + barH * 0.48);

  if (cfg.subline) {
    k.font = `600 ${subPx}px ${FONT_STACK}`;
    k.fillStyle = cfg.accent2;
    k.fillText(cfg.subline, bx + barW + 20 * scale + shift, by + barH * 0.82);
  }
  k.restore();

  // Vertical accent bar
  if (barG > 0.005) {
    const ch = barH * barG;
    const g = k.createLinearGradient(bx, by, bx, by + barH);
    g.addColorStop(0, cfg.accent);
    g.addColorStop(1, cfg.accent2);
    k.fillStyle = g;
    rr(k, bx, by + (barH - ch) / 2, barW, ch, barW / 2);
    k.fill();
  }
}

function drawSwatchCard(k, cw, ch, label, colorHex, scale) {
  // Serrated / pinked editorial fabric swatch card with clean top white header bar
  const headerH = Math.round(ch * 0.22);
  const tooth = Math.max(6, Math.round(9 * scale));
  k.save();
  k.shadowColor = 'rgba(0,0,0,0.42)';
  k.shadowBlur = 18 * scale;
  k.shadowOffsetY = 8 * scale;

  // Fabric body with pinked zigzag bottom edge
  k.beginPath();
  k.moveTo(-cw / 2, -ch / 2);
  k.lineTo(cw / 2, -ch / 2);
  k.lineTo(cw / 2, ch / 2 - tooth);
  const teeth = Math.max(4, Math.floor(cw / (tooth * 1.6)));
  const stepX = cw / teeth;
  for (let i = 0; i < teeth; i++) {
    const rx = cw / 2 - i * stepX;
    k.lineTo(rx - stepX * 0.5, ch / 2);
    k.lineTo(rx - stepX, ch / 2 - tooth);
  }
  k.closePath();
  k.fillStyle = colorHex;
  k.fill();
  k.shadowColor = 'transparent';

  // Subtle woven fabric grain lines
  k.save();
  k.clip();
  k.strokeStyle = 'rgba(255,255,255,0.08)';
  k.lineWidth = Math.max(1, scale);
  for (let gy = -ch / 2 + headerH; gy < ch / 2; gy += 6 * scale) {
    k.beginPath();
    k.moveTo(-cw / 2, gy);
    k.lineTo(cw / 2, gy);
    k.stroke();
  }
  k.restore();

  // Top white editorial spec header bar
  k.fillStyle = '#F7F5F2';
  k.fillRect(-cw / 2, -ch / 2, cw, headerH);
  k.fillStyle = '#181A20';
  const lblPx = Math.max(12, Math.round(18 * scale));
  k.font = `800 ${lblPx}px ${FONT_STACK}`;
  k.textAlign = 'left';
  k.textBaseline = 'middle';
  k.fillText(label, -cw / 2 + 14 * scale, -ch / 2 + headerH * 0.52);
  k.restore();
}

function renderSwatchSweep(k, w, h, u, cfg) {
  // Fast -> Slow Continuous Drift (NEVER 0 px/s!) -> Fast Exit + dynamic rotation + S-curve
  const scale = h / 720;
  const dur = Math.max(1.2, cfg.duration);
  const scrimEnv = Math.sin(Math.PI * clamp(u / dur, 0, 1));
  drawScrim(k, w, h, scrimEnv * cfg.scrim * 0.55, 'center');

  const cw = Math.round(210 * scale);
  const ch = Math.round(280 * scale);
  const colors = [cfg.accent, cfg.accent2, '#1E2430'];
  const labels = [
    cfg.headline.slice(0, 16) || 'EDITION 01',
    cfg.subline.slice(0, 16) || 'SPEC 02',
    'SWATCH 03',
  ];
  const laneX = [w * 0.28, w * 0.50, w * 0.72];
  const dirSign = [-1, 1, -1];

  for (let i = 0; i < 3; i++) {
    const stagger = i * 0.14;
    const localDur = Math.max(0.9, dur - 0.28);
    const p = (u - stagger) / localDur;
    if (p < -0.02 || p > 1.02) continue;

    // Fast entry -> slow continuous upward float (~140 px/s, NEVER 0) -> fast S-curve exit
    const { pos, vel } = fastDriftFast(p, 0.22);
    const yStart = h + ch * 0.85;
    const yEnd = -ch * 0.90;
    const y = lerp(yStart, yEnd, pos);

    // Subtle S-curve horizontal sweep + dynamic entry/mid/exit rotation
    const sCurveX = Math.sin(pos * Math.PI * 2) * 34 * scale * dirSign[i];
    const x = laneX[i] + sCurveX;

    // Dynamic angle: fast ±68° whip-in -> continuous ±21°/s mid-float -> fast ±78° whip-out
    const q = 2 * clamp(p, 0, 1) - 1; // [-1, 1]
    const rotDeg = dirSign[i] * (12 * q + 60 * q * q * q);
    const rotRad = (rotDeg * Math.PI) / 180;

    // Vertical directional motion blur ghost trails proportional to velocity
    const blurSteps = vel > 0.85 ? 4 : 1;
    for (let b = blurSteps - 1; b >= 0; b--) {
      const ghostOffset = b * 14 * scale * Math.max(0, vel - 0.5);
      k.save();
      k.globalAlpha = b === 0 ? 1.0 : (0.18 / b);
      k.translate(x, y + ghostOffset);
      k.rotate(rotRad);
      drawSwatchCard(k, cw, ch, labels[i], colors[i], scale);
      k.restore();
    }
  }
}

window.renderFrame = function(u, cfg) {
  const c = document.getElementById('c');
  if (c.width !== cfg.width || c.height !== cfg.height) {
    c.width = cfg.width;
    c.height = cfg.height;
  }
  const k = c.getContext('2d');
  k.setTransform(1, 0, 0, 1, 0, 0);
  k.clearRect(0, 0, cfg.width, cfg.height);
  if (cfg.preset === 'impact-slam') {
    renderImpactSlam(k, cfg.width, cfg.height, u, cfg);
  } else if (cfg.preset === 'lower-third') {
    renderLowerThird(k, cfg.width, cfg.height, u, cfg);
  } else if (cfg.preset === 'swatch-sweep') {
    renderSwatchSweep(k, cfg.width, cfg.height, u, cfg);
  } else {
    renderMaskReveal(k, cfg.width, cfg.height, u, cfg);
  }
  return c.toDataURL('image/png').slice(22); // strip "data:image/png;base64,"
};
</script>
</body>
</html>
"""


def _extract_stream_rotation(stream: dict) -> int:
    for sd in stream.get("side_data_list") or []:
        rot = sd.get("rotation")
        if rot is not None:
            try:
                return int(round(float(rot)))
            except (TypeError, ValueError):
                pass
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    return 0


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    stream = data["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    duration = float(data["format"]["duration"])
    width = int(stream["width"])
    height = int(stream["height"])
    rotation = _extract_stream_rotation(stream)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "rotation": rotation,
    }


def render_overlay_frames(
    out_dir: Path,
    *,
    width: int,
    height: int,
    fps: float,
    duration: float,
    preset: str,
    headline: str,
    subline: str,
    accent: str,
    accent2: str,
    position: str,
    scrim: float,
    hold_end: bool,
    alive_drift: bool = True,
) -> int:
    from playwright.sync_api import sync_playwright

    total_frames = max(1, int(math.ceil(duration * fps)))
    cfg = {
        "width": width,
        "height": height,
        "duration": duration,
        "preset": preset,
        "headline": headline,
        "subline": subline,
        "accent": accent,
        "accent2": accent2,
        "position": position,
        "scrim": scrim,
        "hold_end": hold_end,
        "alive_drift": alive_drift,
    }

    with sync_playwright() as p:
        launch_kwargs = {"headless": True}
        for candidate in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
            if Path(candidate).exists():
                launch_kwargs["executable_path"] = candidate
                break
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(HTML_TEMPLATE, wait_until="load")
        page.evaluate("() => document.fonts.ready")
        for i in range(total_frames):
            u = i / fps
            b64 = page.evaluate("([u, cfg]) => window.renderFrame(u, cfg)", [u, cfg])
            (out_dir / f"frame_{i:05d}.png").write_bytes(base64.b64decode(b64))
        browser.close()
    return total_frames


def composite_video(
    input_video: Path,
    output_video: Path,
    frames_dir: Path,
    *,
    fps: float,
    start_sec: float,
    duration: float,
    crf: int = 18,
) -> None:
    end_sec = start_sec + duration
    filter_complex = (
        f"[1:v]setpts=PTS-STARTPTS+{start_sec:.6f}/TB[ov];"
        f"[0:v][ov]overlay=0:0:enable='between(t,{start_sec:.6f},{end_sec:.6f})':eof_action=pass:shortest=0[vout]"
    )
    output_video.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_video.stem}_", suffix=".mp4", dir=str(output_video.parent))
    os.close(fd)
    tmp_out = Path(tmp_name)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_video),
        "-framerate", f"{fps:.6f}",
        "-i", str(frames_dir / "frame_%05d.png"),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, output_video)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render Motion Prompt kinetic title/end-card overlay onto a video."
    )
    parser.add_argument("--input", required=True, help="Input MP4 path")
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument(
        "--preset",
        choices=["mask-reveal", "impact-slam", "lower-third", "swatch-sweep"],
        default="mask-reveal",
        help="Animation preset ported from Motion Prompt (#005/#022/#024) + anti-PPT swatch-sweep",
    )
    parser.add_argument("--headline", required=True, help="Main headline text")
    parser.add_argument("--subline", default="", help="Secondary line / CTA pill text")
    parser.add_argument("--start", type=float, default=None, help="Overlay start time in seconds (default: end - duration)")
    parser.add_argument("--duration", type=float, default=3.6, help="Overlay duration in seconds")
    parser.add_argument("--accent", default="#D93829", help="Primary accent hex color")
    parser.add_argument("--accent2", default="#F26B3A", help="Secondary accent hex color")
    parser.add_argument("--position", choices=["top", "bottom", "center"], default="bottom", help="Card vertical placement")
    parser.add_argument("--scrim", type=float, default=0.85, help="Background readability scrim strength (0.0-1.0)")
    parser.add_argument("--exit", action="store_true", help="Animate out before duration ends (default: hold until end)")
    parser.add_argument("--no-alive-drift", action="store_true", help="Disable subtle non-zero hold breathing drift")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality")
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(in_path)
    start_sec = args.start if args.start is not None else max(0.0, meta["duration"] - args.duration)
    dur = min(args.duration, max(0.2, meta["duration"] - start_sec + 0.05))

    tmp_dir = Path(tempfile.mkdtemp(prefix="motion_title_"))
    try:
        n_frames = render_overlay_frames(
            tmp_dir,
            width=meta["width"],
            height=meta["height"],
            fps=meta["fps"],
            duration=dur,
            preset=args.preset,
            headline=args.headline,
            subline=args.subline,
            accent=args.accent,
            accent2=args.accent2,
            position=args.position,
            scrim=args.scrim,
            hold_end=not args.exit,
            alive_drift=not args.no_alive_drift,
        )
        composite_video(
            in_path,
            out_path,
            tmp_dir,
            fps=meta["fps"],
            start_sec=start_sec,
            duration=dur,
            crf=args.crf,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "input": str(in_path),
                    "output": str(out_path),
                    "preset": args.preset,
                    "start_sec": round(start_sec, 3),
                    "duration_sec": round(dur, 3),
                    "rendered_overlay_frames": n_frames,
                    "resolution": f"{meta['width']}x{meta['height']}",
                    "fps": round(meta["fps"], 3),
                },
                ensure_ascii=False,
            )
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

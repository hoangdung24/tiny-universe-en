// Measure Core Web Vitals on a running page with CDP.
// Usage: node scripts/cwv-measure.mjs <url> [--mobile] [--count=1]
// Requires a Chrome/Chromium binary; set CHROME_PATH or pass --chrome=<path>.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const url = args.find((a) => !a.startsWith('--'));
const flag = (name, def) => {
  const a = args.find((x) => x.startsWith(`--${name}=`));
  return a ? a.slice(name.length + 3) : def;
};
const mobile = args.includes('--mobile');
const count = Number(flag('count', '1'));

const CHROME =
  flag('chrome', process.env.CHROME_PATH) ||
  `${process.env.HOME}/Library/Caches/ms-playwright/chromium-1248/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing`;

if (!url) {
  console.error('usage: node scripts/cwv-measure.mjs <url> [--mobile] [--count=N] [--chrome=PATH]');
  process.exit(1);
}

const userDataDir = mkdtempSync(join(tmpdir(), 'cwv-'));

const chrome = spawn(
  CHROME,
  [
    '--headless=new',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-dev-shm-usage',
    '--hide-scrollbars',
    '--window-size=1440,900',
    'about:blank',
  ],
  { stdio: ['ignore', 'ignore', 'pipe'] },
);

let wsUrl = null;
let stderrBuf = '';
chrome.stderr.on('data', (d) => {
  stderrBuf += d.toString();
  const m = stderrBuf.match(/ws:\/\/[^\s]+/);
  if (m && !wsUrl) wsUrl = m[0];
});

function waitFor(fn, timeout = 15000, step = 100) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const tick = () => {
      const v = fn();
      if (v) return resolve(v);
      if (Date.now() - t0 > timeout) return reject(new Error('timeout waiting for ws url\n' + stderrBuf));
      setTimeout(tick, step);
    };
    tick();
  });
}

const rpc = new Map();
let msgId = 0;
async function main() {
  const ws = await waitFor(() => wsUrl);
  const socket = new WebSocket(ws);
  const pending = new Map();
  const events = [];

  const send = (method, params = {}, sessionId) =>
    new Promise((resolve, reject) => {
      const id = ++msgId;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });

  socket.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
    } else if (msg.method) {
      events.push(msg);
    }
  });

  await new Promise((r) => socket.addEventListener('open', r, { once: true }));

  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });

  const S = (method, params) => send(method, params, sessionId);

  await S('Page.enable');
  await S('Runtime.enable');
  await S('Performance.enable');
  await S('Log.enable');
  await S('Network.enable');

  await S('Page.addScriptToEvaluateOnNewDocument', {
    source: `(() => {
      window.__longTasks = [];
      window.__clsSources = [];
      try {
        new PerformanceObserver((l) => {
          for (const e of l.getEntries()) window.__longTasks.push(Math.round(e.duration));
        }).observe({ type: 'longtask', buffered: true });
      } catch {}
      try {
        new PerformanceObserver((l) => {
          window.__lcp = 0;
          for (const e of l.getEntries()) {
            window.__lcp = Math.round(e.startTime);
            window.__lcpEl = e.element ? e.element.tagName + (e.url ? ' ' + e.url : '') : e.url || 'unknown';
            window.__lcpPhases = {
              ttfb: Math.round(e.renderTime - (e.loadTime || 0)),
              loadDelay: Math.round((e.loadTime || 0) - e.startTime),
              loadTime: Math.round(e.loadTime || 0),
              renderDelay: Math.round(e.renderTime - (e.loadTime || 0)),
            };
          }
        }).observe({ type: 'largest-contentful-paint', buffered: true });
      } catch {}
      try {
        const seen = new WeakMap();
        new PerformanceObserver((l) => {
          for (const e of l.getEntries()) {
            if (!e.hadRecentInput) {
              window.__cls = (window.__cls || 0) + e.value;
              for (const s of e.sources || []) {
                const n = s.node;
                const id = n ? (n.tagName || '') + (n.id ? '#' + n.id : '') + (n.className && typeof n.className === 'string' ? '.' + n.className.split(' ')[0] : '') : 'unknown';
                window.__clsSources.push({ id, value: +e.value.toFixed(4) });
              }
            }
          }
        }).observe({ type: 'layout-shift', buffered: true });
      } catch {}
      try {
        let max = 0;
        new PerformanceObserver((l) => {
          for (const e of l.getEntries()) {
            if (e.duration > max) {
              max = Math.round(e.duration);
              window.__inp = max;
              window.__inpTarget = e.target && e.target.tagName ? e.target.tagName : '';
            }
          }
        }).observe({ type: 'event', buffered: true, durationThreshold: 16 });
      } catch {}
      try {
        new PerformanceObserver((l) => {
          for (const e of l.getEntries()) {
            const nav = performance.getEntriesByType('navigation')[0];
            window.__ttfb = Math.round(nav ? nav.responseStart : 0);
            window.__fcp = Math.round(e.startTime);
          }
        }).observe({ type: 'paint', buffered: true });
      } catch {}
      window.addEventListener('load', () => {
        const nav = performance.getEntriesByType('navigation')[0];
        window.__ttfb = Math.round(nav ? nav.responseStart : window.__ttfb || 0);
        window.__resources = performance.getEntriesByType('resource').map((r) => ({
          name: r.name.replace(location.origin, ''),
          type: r.initiatorType,
          size: Math.round(r.transferSize || 0),
          start: Math.round(r.startTime),
          dur: Math.round(r.duration),
        }));
      });
    })();`,
  });

  if (mobile) {
    await S('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 3,
      mobile: true,
    });
    await S('Emulation.setCPUThrottlingRate', { rate: 4 });
    await S('Network.emulateNetworkConditions', {
      offline: false,
      latency: 150,
      downloadThroughput: (1.6 * 1024 * 1024) / 8,
      uploadThroughput: (750 * 1024) / 8,
    });
  }

  const results = [];
  for (let i = 0; i < count; i++) {
    await S('Page.navigate', { url: 'about:blank' });
    await new Promise((r) => setTimeout(r, 200));
    await S('Page.navigate', { url });
    await new Promise((r) => setTimeout(r, 11000));
    const { result } = await S('Runtime.evaluate', {
      expression: `JSON.stringify({
        lcp: window.__lcp || null,
        lcpEl: window.__lcpEl || null,
        cls: window.__cls ?? null,
        clsSources: window.__clsSources || [],
        inp: window.__inp ?? null,
        inpTarget: window.__inpTarget || null,
        fcp: window.__fcp ?? null,
        ttfb: window.__ttfb ?? null,
        longTasks: window.__longTasks || [],
        lcpPhases: window.__lcpPhases || null,
        resourceCount: (window.__resources || []).length,
        slowestResources: (window.__resources || []).sort((a,b)=>b.dur-a.dur).slice(0,12)
      })`,
      returnByValue: true,
    });
    results.push(JSON.parse(result.value));
  }

  console.log(JSON.stringify({ url, mobile, results }, null, 2));

  await S('Page.close').catch(() => {});
  socket.close();
}

main()
  .catch((e) => {
    console.error(e);
    process.exitCode = 1;
  })
  .finally(() => {
    chrome.kill('SIGKILL');
    try {
      rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  });

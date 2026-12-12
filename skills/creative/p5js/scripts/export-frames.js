#!/usr/bin/env node
/**
 * p5.js Skill — Headless Frame Export
 *
 * Captures frames from a p5.js sketch using Puppeteer (headless Chrome).
 * Uses noLoop() + redraw() for DETERMINISTIC frame-by-frame control.
 *
 * IMPORTANT: Your sketch must call noLoop() in setup() and set
 * window._p5Ready = true when initialized. This script calls redraw()
 * for each frame capture, ensuring exact 1:1 correspondence between
 * frameCount and captured frames.
 *
 * If the sketch does NOT set window._p5Ready, the script falls back to
 * a timed capture mode (less precise, may drop/duplicate frames).
 *
 * The sketch is served over http://127.0.0.1 from its own directory (dotfiles
 * excluded). Other network access is limited to GETs of scripts, styles, fonts
 * and images from cdn.jsdelivr.net, cdnjs.cloudflare.com, unpkg.com and
 * Google Fonts; keep other assets next to the sketch.
 *
 * Usage:
 *   node export-frames.js sketch.html [options]
 *
 * Options:
 *   --output <dir>    Output directory (default: ./frames)
 *   --width <px>      Canvas width (default: 1920)
 *   --height <px>     Canvas height (default: 1080)
 *   --frames <n>      Number of frames to capture (default: 1)
 *   --fps <n>         Target FPS for timed fallback mode (default: 30)
 *   --wait <ms>       Wait before first capture (default: 2000)
 *   --selector <sel>  Canvas CSS selector (default: canvas)
 *
 * Examples:
 *   node export-frames.js sketch.html --frames 1                     # single PNG
 *   node export-frames.js sketch.html --frames 300 --fps 30          # 10s at 30fps
 *   node export-frames.js sketch.html --width 3840 --height 2160     # 4K still
 *
 * Sketch template for deterministic capture:
 *   function setup() {
 *     createCanvas(1920, 1080);
 *     pixelDensity(1);
 *     noLoop();                    // REQUIRED for deterministic capture
 *     window._p5Ready = true;      // REQUIRED to signal readiness
 *   }
 *   function draw() { ... }
 */

const puppeteer = require('puppeteer');
const http = require('http');
const net = require('net');
const path = require('path');
const fs = require('fs');

// The sketch is untrusted page content. It is served from a loopback origin
// that only exposes its own directory, and the only other hosts it may reach
// are the CDNs the bundled templates load p5.js and fonts from.
const ALLOWED_REMOTE_HOSTS = new Set([
  'cdn.jsdelivr.net',
  'cdnjs.cloudflare.com',
  'unpkg.com',
  'fonts.googleapis.com',
  'fonts.gstatic.com',
]);
const ALLOWED_REMOTE_TYPES = new Set(['script', 'stylesheet', 'font', 'image']);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.csv': 'text/csv; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.glsl': 'text/plain; charset=utf-8',
  '.frag': 'text/plain; charset=utf-8',
  '.vert': 'text/plain; charset=utf-8',
  '.obj': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
};

// Returns the real path of a regular file inside rootReal, or null. Any path
// segment starting with "." is refused so dotfiles (.env, .ssh, .hermes, ...)
// are never served even when the sketch sits in a home directory.
function resolveSketchFile(rootReal, urlPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath);
  } catch {
    return null;
  }
  if (decoded.includes('\0')) return null;
  const candidate = path.join(rootReal, path.posix.normalize('/' + decoded));
  let real;
  try {
    real = fs.realpathSync(candidate);
  } catch {
    return null;
  }
  const rel = path.relative(rootReal, real);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) return null;
  if (rel.split(path.sep).some(seg => seg.startsWith('.'))) return null;
  return real;
}

function serveSketchFile(rootReal, urlPath, req, res) {
  const real = resolveSketchFile(rootReal, urlPath);
  if (!real) {
    res.writeHead(404).end();
    return;
  }
  let fd;
  try {
    const checked = fs.statSync(real);
    fd = fs.openSync(real, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0));
    const opened = fs.fstatSync(fd);
    if (!opened.isFile() || opened.dev !== checked.dev || opened.ino !== checked.ino) {
      res.writeHead(404).end();
      return;
    }
    const body = fs.readFileSync(fd);
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[path.extname(real).toLowerCase()] || 'application/octet-stream',
      'Content-Length': body.length,
      'Cache-Control': 'no-store',
    });
    res.end(req.method === 'HEAD' ? undefined : body);
  } catch {
    if (!res.headersSent) res.writeHead(404);
    res.end();
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
  }
}

// One loopback server that serves the sketch directory and also acts as
// Chrome's proxy, so every request the browser makes (pages, workers,
// service workers, WebSockets) is limited to this origin and the CDN list.
function startSketchServer(rootReal) {
  return new Promise((resolve, reject) => {
    const server = http.createServer();
    let ownHost = null;

    server.on('request', (req, res) => {
      let url;
      try {
        url = new URL(req.url, `http://${ownHost}`);
      } catch {
        res.writeHead(400).end();
        return;
      }
      if (url.protocol !== 'http:' || url.host !== ownHost) {
        res.writeHead(403).end();
        return;
      }
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405).end();
        return;
      }
      serveSketchFile(rootReal, url.pathname, req, res);
    });

    server.on('connection', socket => socket.on('error', () => socket.destroy()));
    server.on('clientError', (err, socket) => socket.destroy());

    server.on('connect', (req, clientSocket, head) => {
      clientSocket.on('error', () => clientSocket.destroy());
      const match = /^([A-Za-z0-9.-]+):(\d+)$/.exec(req.url || '');
      const host = match ? match[1].toLowerCase() : '';
      if (!match || match[2] !== '443' || !ALLOWED_REMOTE_HOSTS.has(host)) {
        clientSocket.end('HTTP/1.1 403 Forbidden\r\n\r\n');
        return;
      }
      const upstream = net.connect(443, host, () => {
        clientSocket.write('HTTP/1.1 200 Connection Established\r\n\r\n');
        if (head && head.length) upstream.write(head);
        upstream.pipe(clientSocket);
        clientSocket.pipe(upstream);
      });
      upstream.on('error', () => clientSocket.destroy());
      clientSocket.on('close', () => upstream.destroy());
    });

    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      ownHost = `127.0.0.1:${server.address().port}`;
      resolve({ server, origin: `http://${ownHost}`, proxy: ownHost });
    });
  });
}

function isAllowedPageRequest(request, origin) {
  let url;
  try {
    url = new URL(request.url());
  } catch {
    return false;
  }
  if (url.protocol === 'data:' || url.protocol === 'blob:') return true;
  if (url.origin === origin) return true;
  return (
    url.protocol === 'https:' &&
    ALLOWED_REMOTE_HOSTS.has(url.hostname) &&
    request.method() === 'GET' &&
    ALLOWED_REMOTE_TYPES.has(request.resourceType())
  );
}

// Parse CLI arguments
function parseArgs() {
  const args = process.argv.slice(2);
  const opts = {
    input: null,
    output: './frames',
    width: 1920,
    height: 1080,
    frames: 1,
    fps: 30,
    wait: 2000,
    selector: 'canvas',
  };

  for (let i = 0; i < args.length; i++) {
    if (args[i].startsWith('--')) {
      const key = args[i].slice(2);
      const val = args[i + 1];
      if (key in opts && val !== undefined) {
        opts[key] = isNaN(Number(val)) ? val : Number(val);
        i++;
      }
    } else if (!opts.input) {
      opts.input = args[i];
    }
  }

  if (!opts.input) {
    console.error('Usage: node export-frames.js <sketch.html> [options]');
    process.exit(1);
  }

  return opts;
}

async function main() {
  const opts = parseArgs();
  const inputPath = path.resolve(opts.input);

  if (!fs.existsSync(inputPath)) {
    console.error(`File not found: ${inputPath}`);
    process.exit(1);
  }

  // Create output directory
  fs.mkdirSync(opts.output, { recursive: true });

  console.log(`Capturing ${opts.frames} frame(s) from ${opts.input}`);
  console.log(`Resolution: ${opts.width}x${opts.height}`);
  console.log(`Output: ${opts.output}/`);

  const sketchReal = fs.realpathSync(inputPath);
  const { server, origin, proxy } = await startSketchServer(path.dirname(sketchReal));

  const browser = await puppeteer.launch({
    headless: 'new',
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-gpu',
      '--disable-dev-shm-usage',
      `--proxy-server=http://${proxy}`,
      '--proxy-bypass-list=<-loopback>',
      '--force-webrtc-ip-handling-policy=disable_non_proxied_udp',
    ],
  });

  try {
    await capture(browser, opts, `${origin}/${encodeURIComponent(path.basename(sketchReal))}`, origin);
  } finally {
    await browser.close();
    server.close();
  }
}

async function capture(browser, opts, sketchUrl, origin) {
  const page = await browser.newPage();

  await page.setBypassServiceWorker(true);
  await page.setRequestInterception(true);
  page.on('request', request => {
    if (request.isInterceptResolutionHandled()) return;
    if (isAllowedPageRequest(request, origin)) {
      request.continue();
    } else {
      request.abort('blockedbyclient');
    }
  });

  await page.setViewport({
    width: opts.width,
    height: opts.height,
    deviceScaleFactor: 1,
  });

  await page.goto(sketchUrl, { waitUntil: 'networkidle0', timeout: 30000 });

  // Wait for canvas to appear
  await page.waitForSelector(opts.selector, { timeout: 10000 });

  // Detect capture mode: deterministic (noLoop+redraw) vs timed (fallback)
  let deterministic = false;
  try {
    await page.waitForFunction('window._p5Ready === true', { timeout: 5000 });
    deterministic = true;
    console.log(`Mode: deterministic (noLoop + redraw)`);
  } catch {
    console.log(`Mode: timed fallback (sketch does not set window._p5Ready)`);
    console.log(`  For frame-perfect capture, add noLoop() and window._p5Ready=true to setup()`);
    await new Promise(r => setTimeout(r, opts.wait));
  }

  const startTime = Date.now();

  for (let i = 0; i < opts.frames; i++) {
    if (deterministic) {
      // Advance exactly one frame
      await page.evaluate(() => { redraw(); });
      // Brief settle time for render to complete
      await new Promise(r => setTimeout(r, 20));
    }

    const frameName = `frame-${String(i).padStart(4, '0')}.png`;
    const framePath = path.join(opts.output, frameName);

    // Capture the canvas element
    const canvas = await page.$(opts.selector);
    if (!canvas) {
      console.error('Canvas element not found');
      break;
    }

    await canvas.screenshot({ path: framePath, type: 'png' });

    // Progress
    if (i % 30 === 0 || i === opts.frames - 1) {
      const pct = ((i + 1) / opts.frames * 100).toFixed(1);
      const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
      process.stdout.write(`\r  Frame ${i + 1}/${opts.frames} (${pct}%) — ${elapsed}s`);
    }

    // In timed mode, wait between frames
    if (!deterministic && i < opts.frames - 1) {
      await new Promise(r => setTimeout(r, 1000 / opts.fps));
    }
  }

  console.log('\n  Done.');
}

main().catch(err => {
  console.error('Error:', err.message);
  process.exit(1);
});

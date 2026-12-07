// Runs extension/content.js against a fake YouTube page, video element and
// MediaRecorder, ticking its one second timer by hand.
// Run with: node --test tests/extension
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const SOURCE = readFileSync(new URL("../../extension/content.js", import.meta.url), "utf8");
const VIDEO = "abcdefghijk";

class FakeRecorder {
  constructor(stream, options) {
    this.state = "inactive";
    this.options = options;
  }
  start() { this.state = "recording"; }
  pause() { this.state = "paused"; }
  resume() { this.state = "recording"; }
  stop() {
    this.state = "inactive";
    this.ondataavailable({ data: new Blob(["fake opus"]) });
    this.onstop();
  }
}

class FakeFileReader {
  readAsDataURL(blob) {
    blob.arrayBuffer().then((buffer) => {
      this.result = `data:audio/webm;base64,${Buffer.from(buffer).toString("base64")}`;
      this.onload();
    });
  }
}

function page({ url = `https://www.youtube.com/watch?v=${VIDEO}`, captureFails = 0 } = {}) {
  const sent = [];
  const listeners = {};
  let messageListener = null;
  let timer = null;
  const player = { classList: { contains: (name) => name === "ad-showing" && video.ad } };
  const video = {
    currentSrc: "blob:video", paused: false, ended: false, playbackRate: 1, ad: false,
    closest: () => player,
    getBoundingClientRect: () => ({ width: 640, height: 360, top: 0, bottom: 360 }),
    captureStream: () => {
      if (captureFails > 0) {
        captureFails -= 1;
        return { getAudioTracks: () => [] };
      }
      return { getAudioTracks: () => [{ stop() {} }] };
    },
  };
  const location = { href: url };
  const dataset = {};
  const document = {
    documentElement: { dataset },
    querySelector: (sel) => (sel === "#movie_player video" ? video : null),
    querySelectorAll: () => [video],
    addEventListener: (name, fn) => { listeners[name] = fn; },
  };
  const chrome = {
    runtime: {
      sendMessage: (message) => { sent.push(message); return Promise.resolve(); },
      onMessage: { addListener: (fn) => { messageListener = fn; } },
    },
  };
  const context = {
    chrome, document, location, window: { innerHeight: 800 }, URL, Blob, console: { debug() {} },
    MediaStream: class { constructor(tracks) { this.tracks = tracks; } getTracks() { return this.tracks; } },
    MediaRecorder: FakeRecorder, FileReader: FakeFileReader, Date, Math,
    setInterval: (fn) => { timer = fn; return 1; }, clearInterval: () => { timer = null; },
  };
  const load = () => vm.runInNewContext(SOURCE, context);
  load();

  const ticks = async (n) => {
    for (let i = 0; i < n; i++) timer && timer();
    await new Promise((resolve) => setTimeout(resolve, 5)); // let the clip encode
  };
  const ask = (videoId = VIDEO) => new Promise((resolve) => {
    messageListener({ type: "requestClip", videoId }, {}, resolve);
  });
  return { video, location, sent, ticks, ask, load, listeners, alive: () => timer !== null };
}

test("20 seconds of playback make a clip that is ready when asked", async () => {
  const p = page();
  await p.ticks(21);
  const reply = await p.ask();
  assert.equal(reply.status, "ready");
  assert.equal(Buffer.from(reply.audioBase64, "base64").toString(), "fake opus");
  assert.deepEqual(p.sent, []); // nothing leaves the page until asked
});

test("asked early: reports progress, then sends the clip on its own", async () => {
  const p = page();
  await p.ticks(6);
  const reply = await p.ask();
  assert.equal(reply.status, "listening");
  assert.equal(reply.seconds, 6); // the script also ticks once when it loads
  await p.ticks(15);
  assert.ok(p.sent.some((m) => m.type === "voiceProgress" && m.seconds === 10));
  const clip = p.sent.find((m) => m.type === "clipReady");
  assert.ok(clip && clip.videoId === VIDEO && clip.audioBase64);
});

test("paused time, ads and sped up playback do not count", async () => {
  const p = page();
  await p.ticks(6);
  p.video.paused = true;
  await p.ticks(5);
  p.video.paused = false;
  p.video.ad = true;
  await p.ticks(5);
  p.video.ad = false;
  p.video.playbackRate = 2;
  await p.ticks(5);
  p.video.playbackRate = 1;
  await p.ticks(1); // resumes recording, the resume tick itself is not counted
  const reply = await p.ask();
  assert.equal(reply.status, "listening");
  assert.equal(reply.seconds, 6); // only the 6 playing ticks before the pause
  assert.equal(reply.waiting, null);
});

test("waiting reasons are reported while asked", async () => {
  const p = page();
  await p.ask();
  p.video.paused = true;
  await p.ticks(1);
  assert.equal(p.sent.at(-1).waiting, "paused");
  p.video.paused = false;
  p.video.ad = true;
  await p.ticks(1);
  assert.equal(p.sent.at(-1).waiting, "ad");
});

test("moving to another video drops the clip and says so if it was wanted", async () => {
  const p = page();
  await p.ticks(5);
  await p.ask();
  p.location.href = "https://www.youtube.com/watch?v=zzzzzzzzzzz";
  await p.ticks(1);
  assert.ok(p.sent.some((m) => m.type === "voiceUnavailable" && m.reason === "left"));
  assert.equal((await p.ask(VIDEO)).reason, "other_video");
  assert.equal((await p.ask("zzzzzzzzzzz")).status, "listening");
});

test("Shorts URLs work", async () => {
  const p = page({ url: `https://www.youtube.com/shorts/${VIDEO}` });
  await p.ticks(21);
  assert.equal((await p.ask()).status, "ready");
});

test("audio that is not ready yet is retried, then given up on", async () => {
  const late = page({ captureFails: 3 });
  await late.ticks(25);
  assert.equal((await late.ask()).status, "ready");

  const never = page({ captureFails: 1000 });
  await never.ticks(12);
  const reply = await never.ask();
  assert.equal(reply.status, "unavailable");
  assert.equal(reply.reason, "failed");
});

test("a newer copy of the script retires the older one", async () => {
  const p = page();
  await p.ticks(3);
  p.load(); // injected again into the same page
  await p.ticks(21);
  assert.equal((await p.ask()).status, "ready"); // only the new copy answers
});

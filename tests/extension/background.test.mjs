// Runs extension/background.js against a fake chrome API and a fake backend.
// Run with: node --test tests/extension
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const SOURCE = readFileSync(new URL("../../extension/background.js", import.meta.url), "utf8");
const VIDEO = "abcdefghijk";
const TAB = 7;
const CLIP = { status: "ready", audioBase64: btoa("fake webm"), mimeType: "audio/webm" };

function result(audio, silent = false) {
  if (silent) audio = false;
  return { video_id: VIDEO, overall: audio ? 0.9 : 0.4, verdict: audio ? "likely_ai" : "unsure",
           voice: audio ? 0.95 : null, visuals: 0.3, metadata: 0.2, reasons: [], audio_used: audio };
}

// clipReplies: what the content script answers to each requestClip, in order.
// injectFixes: no listener until the worker injects one, then clipReplies apply
function load({ cached = null, clipReplies = [], postFails = false, injectFixes = false,
                silentAudio = false } = {}) {
  let injected = false;
  const store = {};
  const calls = [];
  let listener = null;
  const replies = [...clipReplies];
  const chrome = {
    storage: { session: {
      get: async (key) => (key in store ? { [key]: store[key] } : {}),
      set: async (items) => Object.assign(store, items),
    } },
    action: { setBadgeText: async () => {}, setBadgeBackgroundColor: async () => {},
              setBadgeTextColor: async () => {} },
    tabs: {
      sendMessage: async (tabId, message) => {
        calls.push(["requestClip"]);
        if (!replies.length || (injectFixes && !injected)) throw new Error("no content script");
        return replies.length > 1 ? replies.shift() : replies[0];
      },
      query: async () => [],
    },
    scripting: { executeScript: async () => {
      calls.push(["inject"]);
      injected = true;
    } },
    runtime: {
      onMessage: { addListener: (fn) => { listener = fn; } },
      onInstalled: { addListener: () => {} },
    },
  };
  const fetch = async (url, options = {}) => {
    if (!options.method) {
      calls.push(["GET"]);
      return cached ? new Response(JSON.stringify(cached)) : new Response("{}", { status: 404 });
    }
    const withAudio = options.body.has("audio");
    calls.push(["POST", withAudio]);
    if (postFails && withAudio) return new Response(JSON.stringify({ detail: "boom" }), { status: 502 });
    return new Response(JSON.stringify(result(withAudio, silentAudio)));
  };
  const context = { chrome, fetch, FormData, Blob, Response, atob, btoa, console, Date,
                    importScripts: () => {}, API_BASE: "http://test" };
  vm.runInNewContext(SOURCE, context);

  const send = (message, fromTab = true) => new Promise((resolve) => {
    listener(message, fromTab ? { tab: { id: TAB } } : {}, resolve);
  });
  // through JSON, like chrome.storage, so objects from the sandbox compare normally
  const state = () => JSON.parse(JSON.stringify(store[`video:${VIDEO}`]));
  return { send, state, calls };
}

const click = (bg, force = false) => bg.send({ type: "startScan", videoId: VIDEO, tabId: TAB, force }, false);

test("clip already heard: one scan with the voice, nothing pending", async () => {
  const bg = load({ clipReplies: [CLIP] });
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"], ["requestClip"], ["POST", true]]);
  assert.equal(bg.state().state, "done");
  assert.equal(bg.state().voice, null);
  assert.equal(bg.state().result.audio_used, true);
});

test("still listening: instant result first, then the voice result", async () => {
  const listening = { status: "listening", seconds: 4, waiting: null };
  const bg = load({ clipReplies: [listening] });
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"], ["requestClip"], ["POST", false], ["requestClip"]]);
  assert.equal(bg.state().result.audio_used, false);
  assert.deepEqual(bg.state().voice, { status: "listening", seconds: 4, waiting: null });

  await bg.send({ type: "voiceProgress", videoId: VIDEO, seconds: 12, waiting: "paused" });
  assert.deepEqual(bg.state().voice, { status: "listening", seconds: 12, waiting: "paused" });

  await bg.send({ type: "clipReady", videoId: VIDEO, ...CLIP });
  assert.deepEqual(bg.calls.at(-1), ["POST", true]);
  assert.equal(bg.state().voice, null);
  assert.equal(bg.state().result.audio_used, true);
});

test("clip finishes while the instant scan is running: used straight away", async () => {
  const bg = load({ clipReplies: [{ status: "listening", seconds: 19 }, CLIP] });
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"], ["requestClip"], ["POST", false], ["requestClip"], ["POST", true]]);
  assert.equal(bg.state().voice, null);
  assert.equal(bg.state().result.audio_used, true);
});

test("cached with voice: no scan, no clip needed", async () => {
  const bg = load({ cached: result(true) });
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"]]);
  assert.equal(bg.state().result.audio_used, true);
});

test("cached without voice: shown at once, voice check still runs", async () => {
  const bg = load({ cached: result(false), clipReplies: [{ status: "listening", seconds: 0 }] });
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"], ["requestClip"], ["requestClip"]]);
  assert.equal(bg.state().voice.status, "listening");
});

test("no listener even after injecting: instant result, voice says why", async () => {
  const bg = load();
  await click(bg);
  assert.deepEqual(bg.calls, [["GET"], ["requestClip"], ["inject"], ["requestClip"], ["POST", false]]);
  assert.deepEqual(bg.state().voice, { status: "unavailable", reason: "no_listener" });
});

test("tab opened before the extension: listener injected, voice check runs", async () => {
  const bg = load({ injectFixes: true, clipReplies: [{ status: "listening", seconds: 0 }] });
  await click(bg);
  assert.deepEqual(bg.calls.slice(0, 4), [["GET"], ["requestClip"], ["inject"], ["requestClip"]]);
  assert.equal(bg.state().voice.status, "listening");
});

test("an old listener that answers without a status counts as missing", async () => {
  const bg = load({ clipReplies: [{ ok: true }] });
  await click(bg);
  assert.ok(bg.calls.some(([name]) => name === "inject"));
  assert.equal(bg.state().voice.reason, "no_listener");
});

test("silent clip: result kept, voice says the audio was silent", async () => {
  const bg = load({ clipReplies: [CLIP], silentAudio: true });
  await click(bg);
  assert.deepEqual(bg.state().voice, { status: "unavailable", reason: "silent" });
});

test("voice scan fails: the instant result stays on screen", async () => {
  const bg = load({ clipReplies: [{ status: "listening", seconds: 0 }], postFails: true });
  await click(bg);
  await bg.send({ type: "clipReady", videoId: VIDEO, ...CLIP });
  assert.equal(bg.state().state, "done");
  assert.equal(bg.state().result.audio_used, false);
  assert.deepEqual(bg.state().voice, { status: "unavailable", reason: "server" });
});

test("leaving the video before 20 seconds: voice marked not checked", async () => {
  const bg = load({ clipReplies: [{ status: "listening", seconds: 3 }] });
  await click(bg);
  await bg.send({ type: "voiceUnavailable", videoId: VIDEO, reason: "left" });
  assert.deepEqual(bg.state().voice, { status: "unavailable", reason: "left" });
});

test("progress after the voice is in does not overwrite the result", async () => {
  const bg = load({ clipReplies: [CLIP] });
  await click(bg);
  await bg.send({ type: "voiceProgress", videoId: VIDEO, seconds: 5 });
  assert.equal(bg.state().voice, null);
});

test("opening the popup again does not rescan", async () => {
  const bg = load({ clipReplies: [CLIP] });
  await click(bg);
  const before = bg.calls.length;
  await click(bg);
  assert.equal(bg.calls.length, before);
});

test("rescan skips the cache", async () => {
  const bg = load({ cached: result(true), clipReplies: [CLIP] });
  await click(bg, true);
  assert.deepEqual(bg.calls, [["requestClip"], ["POST", true]]);
});

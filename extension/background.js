// All scan work happens here because the popup closes when the user clicks away.
// State lives in chrome.storage.session keyed by video ID, the popup only renders it.
// The worker can be shut down at any time, so nothing important is kept in variables.
//
// A scan never waits for audio. The content script has been listening while you
// watch: if it already has 20 seconds, the scan uses them. If not, the scan scores
// visuals and metadata right away, and scores again with the voice once the
// content script has heard enough.

importScripts("config.js");

const STALE_MS = { scoring: 120000 };
const BADGE_COLORS = { likely_ai: "#d93025", unsure: "#80868b", likely_human: "#188038" };

function stateKey(videoId) {
  return `video:${videoId}`;
}

async function getState(videoId) {
  const key = stateKey(videoId);
  const stored = await chrome.storage.session.get(key);
  return stored[key] || { state: "idle" };
}

async function setState(videoId, state) {
  await chrome.storage.session.set({
    [stateKey(videoId)]: { ...state, updatedAt: Date.now() },
  });
}

async function setBadge(tabId, result) {
  if (tabId == null) return;
  try {
    if (!result) {
      await chrome.action.setBadgeText({ tabId, text: "" });
      return;
    }
    await chrome.action.setBadgeBackgroundColor({
      tabId,
      color: BADGE_COLORS[result.verdict] || BADGE_COLORS.unsure,
    });
    await chrome.action.setBadgeTextColor({ tabId, color: "#ffffff" });
    await chrome.action.setBadgeText({ tabId, text: `${Math.round(result.overall * 100)}%` });
  } catch (e) {
    // the tab was closed while we were working
  }
}

// voice is null once the result includes the voice, otherwise where the voice check is:
// { status: "listening", seconds, waiting } | { status: "checking" }
// | { status: "unavailable", reason } with reason no_listener, failed, left, silent or server
async function finish(videoId, tabId, result, voice = null) {
  await setState(videoId, { state: "done", result, voice });
  await setBadge(tabId, result);
}

function isBusy(current) {
  const limit = STALE_MS[current.state];
  // a stale state means the worker died partway, so it is safe to restart
  return limit !== undefined && Date.now() - (current.updatedAt || 0) < limit;
}

async function errorMessage(response) {
  if (response.status === 429) return "Too many scans, try again in a minute";
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch (e) {
    // no JSON body, use the generic message below
  }
  return "The server could not score this video";
}

function base64ToBlob(base64, mimeType) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mimeType });
}

// POST /score. Returns { result } or { error }
async function postScore(videoId, clip) {
  const form = new FormData();
  form.append("video_id", videoId);
  if (clip) form.append("audio", base64ToBlob(clip.audioBase64, clip.mimeType), "clip.webm");
  let response;
  try {
    response = await fetch(`${API_BASE}/score`, { method: "POST", body: form });
  } catch (e) {
    return { error: "Could not reach the server" };
  }
  if (!response.ok) return { error: await errorMessage(response) };
  return { result: await response.json() };
}

// GET /score/{id}. Returns { result }, {} when nothing is cached, or { error }
async function cachedScore(videoId) {
  let response;
  try {
    response = await fetch(`${API_BASE}/score/${videoId}`);
  } catch (e) {
    return { error: "Could not reach the server" };
  }
  if (response.ok) return { result: await response.json() };
  if (response.status === 404) return {};
  return { error: await errorMessage(response) };
}

// starts the listener in a tab that does not have one, for example a YouTube tab
// that was open before the extension was installed or updated
async function injectListener(tabId) {
  try {
    await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
    return true;
  } catch (e) {
    return false;
  }
}

async function askForClip(tabId, videoId) {
  try {
    const reply = await chrome.tabs.sendMessage(tabId, { type: "requestClip", videoId });
    // an old copy of the listener answers without a status
    return reply && reply.status ? reply : null;
  } catch (e) {
    return null; // nothing is listening in this tab
  }
}

// asks the content script for the audio it has heard, starting it if it is missing
async function requestClip(tabId, videoId) {
  let reply = await askForClip(tabId, videoId);
  if (!reply && (await injectListener(tabId))) reply = await askForClip(tabId, videoId);
  return reply || { status: "unavailable", reason: "no_listener" };
}

function voiceFromReply(reply) {
  return reply.status === "listening"
    ? { status: "listening", seconds: reply.seconds || 0, waiting: reply.waiting || null }
    : { status: "unavailable", reason: reply.reason || "failed" };
}

async function startScan(videoId, tabId, force) {
  const current = await getState(videoId);
  if (isBusy(current)) return;
  if (current.state === "done" && !force) {
    await setBadge(tabId, current.result);
    return;
  }

  await setState(videoId, { state: "scoring" });
  await setBadge(tabId, null);

  let instant = null;
  if (!force) {
    const cached = await cachedScore(videoId);
    if (cached.error) {
      await setState(videoId, { state: "error", error: cached.error });
      return;
    }
    if (cached.result && cached.result.audio_used) {
      await finish(videoId, tabId, cached.result);
      return;
    }
    instant = cached.result || null; // cached without voice, still worth a voice check
  }

  const clip = await requestClip(tabId, videoId);
  if (clip.status === "ready") {
    await scoreWithClip(videoId, tabId, clip);
    return;
  }

  if (!instant) {
    const scored = await postScore(videoId, null);
    if (scored.error) {
      await setState(videoId, { state: "error", error: scored.error });
      return;
    }
    instant = scored.result;
  }
  // the clip may have finished while we were waiting on the server
  const latest = clip.status === "listening" ? await requestClip(tabId, videoId) : clip;
  if (latest.status === "ready") {
    await finish(videoId, tabId, instant, { status: "checking" });
    await scoreWithClip(videoId, tabId, latest);
    return;
  }
  await finish(videoId, tabId, instant, voiceFromReply(latest));
}

// scores again with the voice, keeping any result we already show on screen
async function scoreWithClip(videoId, tabId, clip) {
  const current = await getState(videoId);
  const shown = current.state === "done" ? current.result : null;
  if (shown) await setState(videoId, { state: "done", result: shown, voice: { status: "checking" } });
  else await setState(videoId, { state: "scoring" });

  const scored = await postScore(videoId, clip);
  if (scored.error) {
    if (shown) await finish(videoId, tabId, shown, { status: "unavailable", reason: "server" });
    else await setState(videoId, { state: "error", error: scored.error });
    return;
  }
  // the server leaves the voice out when the clip is silent, for example a muted tab
  const voice = scored.result.audio_used ? null : { status: "unavailable", reason: "silent" };
  await finish(videoId, tabId, scored.result, voice);
}

async function updateVoice(videoId, voice) {
  const current = await getState(videoId);
  // only a result that is still waiting for its voice check changes
  if (current.state !== "done" || !current.voice || current.voice.status !== "listening") return;
  await setState(videoId, { ...current, voice });
}

async function handleMessage(message, sender) {
  const { type, videoId } = message;
  const tabId = sender.tab ? sender.tab.id : message.tabId;

  switch (type) {
    // from the popup
    case "startScan":
      await startScan(videoId, tabId, Boolean(message.force));
      break;

    // from the content script
    case "voiceProgress":
      await updateVoice(videoId, {
        status: "listening", seconds: message.seconds, waiting: message.waiting || null,
      });
      break;
    case "clipReady": {
      const current = await getState(videoId);
      if (current.state === "done" && current.voice) await scoreWithClip(videoId, tabId, message);
      break;
    }
    case "voiceUnavailable":
      await updateVoice(videoId, { status: "unavailable", reason: message.reason || "failed" });
      break;
    case "navigated": {
      const current = videoId ? await getState(videoId) : null;
      await setBadge(tabId, current && current.state === "done" ? current.result : null);
      break;
    }
  }
}

// YouTube tabs that are already open get the listener without a refresh
chrome.runtime.onInstalled.addListener(async () => {
  const tabs = await chrome.tabs.query({ url: "https://www.youtube.com/*" });
  await Promise.all(tabs.map((tab) => injectListener(tab.id)));
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  // requestClip is answered by the content script, not here
  if (message.type === "requestClip") return false;
  handleMessage(message, sender)
    .catch((e) => console.error("scan failed", e))
    .finally(() => sendResponse({ ok: true }));
  return true; // keeps the channel open until the work above is finished
});

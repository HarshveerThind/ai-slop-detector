// Renders whatever state the background worker has stored, and nothing else.

const RECORD_SECONDS = 20;
const VERDICT_TEXT = {
  likely_ai: "Likely AI",
  unsure: "Unsure",
  likely_human: "Likely human",
};

const el = (id) => document.getElementById(id);

let videoId = null;
let tabId = null;

function videoIdFromUrl(rawUrl) {
  let url;
  try {
    url = new URL(rawUrl);
  } catch (e) {
    return null;
  }
  if (!/(^|\.)youtube\.com$/.test(url.hostname)) return null;
  if (url.pathname === "/watch") return url.searchParams.get("v");
  const shorts = url.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})/);
  return shorts ? shorts[1] : null;
}

function send(type, extra = {}) {
  chrome.runtime.sendMessage({ type, videoId, tabId, ...extra }).catch(() => {});
}

function showMessage(text, { button = null, onClick = null } = {}) {
  el("result").hidden = true;
  el("message").hidden = false;
  el("message-text").textContent = text;
  el("progress").hidden = true;

  el("message-button").hidden = !button;
  if (button) {
    el("message-button").textContent = button;
    el("message-button").onclick = onClick;
  }
}

function renderScore(id, value, pendingText = null, pendingFill = 0) {
  const row = el(id);
  const available = value !== null && value !== undefined;
  let text = "not available";
  let fill = 0;
  if (pendingText) {
    text = pendingText;
    fill = pendingFill;
  } else if (available) {
    text = `${Math.round(value * 100)}%`;
    fill = value;
  }
  row.querySelector(".score-value").textContent = text;
  row.querySelector(".fill").style.width = `${fill * 100}%`;
  row.classList.toggle("pending", Boolean(pendingText));
}

// short text for the voice row while the voice check is not in the result yet
function voiceRowText(voice) {
  if (voice.status === "checking") return "checking";
  if (voice.status === "unavailable") return "not checked";
  if (voice.waiting === "ad") return "after the ad";
  if (voice.waiting === "paused" || voice.waiting === "no_video") return "play to check";
  if (voice.waiting === "speed") return "needs 1x speed";
  return `listening ${voice.seconds}/${RECORD_SECONDS}s`;
}

// one line under the headline that says what happens next
function voiceNoteText(voice) {
  if (voice.status === "checking") return "Checking the voice, the score will update";
  if (voice.status === "unavailable") {
    return {
      no_listener: "Voice not checked. Refresh the YouTube tab, play the video, then press Rescan",
      failed: "Voice not checked, this video's audio could not be captured",
      left: "Voice not checked, you left the video before 20 seconds played",
      silent: "Voice not checked, the audio was silent. Unmute the video, then press Rescan",
      server: "Voice check failed on the server, press Rescan to try again",
    }[voice.reason] || "Voice not checked. Play the video with sound, then press Rescan";
  }
  if (voice.waiting === "ad") return "The voice check continues after the ad";
  if (voice.waiting === "paused" || voice.waiting === "no_video") {
    return "Play the video and the voice check finishes on its own";
  }
  if (voice.waiting === "speed") return "Set the playback speed to Normal to check the voice";
  return "Listening for the voice check, the score will update on its own";
}

function showResult(result, voice) {
  el("message").hidden = true;
  el("result").hidden = false;

  el("verdict").textContent = VERDICT_TEXT[result.verdict] || result.verdict;
  el("verdict").className = result.verdict;
  // the number is always the chance of AI, spelled out so it is never read as
  // the chance of the verdict next to it
  el("overall").textContent = `${Math.round(result.overall * 100)}% chance it's AI`;
  el("overall").className = result.verdict;

  el("voice-note").hidden = !voice;
  if (voice) el("voice-note").textContent = voiceNoteText(voice);

  if (voice) {
    const fill = voice.status === "listening" ? (voice.seconds || 0) / RECORD_SECONDS : 0;
    renderScore("score-voice", null, voiceRowText(voice), fill);
  } else {
    renderScore("score-voice", result.voice);
  }
  renderScore("score-visuals", result.visuals);
  renderScore("score-metadata", result.metadata);

  const reasons = el("reasons");
  reasons.replaceChildren(
    ...result.reasons.map((reason) => {
      const item = document.createElement("li");
      item.textContent = reason;
      return item;
    })
  );
}

function render(current) {
  switch (current.state) {
    case "scoring":
      showMessage("Scoring this video");
      break;
    case "done":
      showResult(current.result, current.voice || null);
      break;
    case "error":
      showMessage(current.error || "Something went wrong", {
        button: "Try again",
        onClick: () => send("startScan", { force: true }),
      });
      break;
    default:
      showMessage("Starting scan");
  }
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  videoId = tab ? videoIdFromUrl(tab.url || "") : null;
  tabId = tab ? tab.id : null;

  if (!videoId) {
    showMessage("Open a YouTube video to scan it");
    return;
  }

  const key = `video:${videoId}`;
  const stored = await chrome.storage.session.get(key);
  render(stored[key] || { state: "idle" });

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "session" && changes[key] && changes[key].newValue) {
      render(changes[key].newValue);
    }
  });

  el("rescan").onclick = () => send("startScan", { force: true });
  send("startScan");
}

init();

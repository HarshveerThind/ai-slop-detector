// Renders whatever state the background worker has stored, and nothing else.

const RECORD_SECONDS = 20;
const GAUGE_LENGTH = 326.73; // circumference of the gauge circle, 2 * pi * 52
const HIGH = 0.5; // sub-scores at or above this are shown in red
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

function showMessage(text, { loading = false, button = null, onClick = null } = {}) {
  el("result").hidden = true;
  el("message").hidden = false;
  el("message-text").textContent = text;
  el("spinner").hidden = !loading;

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
  row.classList.toggle("high", !pendingText && available && value >= HIGH);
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

// one line under the verdict that says what happens next
function voiceNoteText(voice) {
  if (voice.status === "checking") return "Checking the voice, the score will update";
  if (voice.status === "unavailable") {
    return {
      no_listener: "Voice not checked. Refresh the YouTube tab, play the video, then scan again",
      failed: "Voice not checked, this video's audio could not be captured",
      left: "Voice not checked, you left the video before 20 seconds played",
      silent: "Voice not checked, the audio was silent. Unmute the video, then scan again",
      server: "Voice check failed on the server, scan again to try again",
    }[voice.reason] || "Voice not checked. Play the video with sound, then scan again";
  }
  if (voice.waiting === "ad") return "The voice check continues after the ad";
  if (voice.waiting === "paused" || voice.waiting === "no_video") {
    return "Play the video and the voice check finishes on its own";
  }
  if (voice.waiting === "speed") return "Set the playback speed to Normal to check the voice";
  return "Listening for the voice check, the score will update on its own";
}

function renderGauge(result) {
  const overall = Math.max(0, Math.min(1, result.overall));
  el("overall-number").textContent = `${Math.round(overall * 100)}%`;
  el("gauge").className = `gauge ${result.verdict}`;
  el("gauge-fill").style.strokeDashoffset = `${GAUGE_LENGTH * (1 - overall)}`;
  el("verdict").textContent = VERDICT_TEXT[result.verdict] || result.verdict;
  el("verdict").className = `pill ${result.verdict}`;
}

function showResult(result, voice) {
  el("message").hidden = true;
  el("result").hidden = false;

  renderGauge(result);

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

  // the thumbnail has its own card and never feeds the overall score.
  // Older backends do not send it, then the card stays hidden
  const hasThumbnail = result.thumbnail !== null && result.thumbnail !== undefined;
  el("thumbnail-card").hidden = !hasThumbnail;
  if (hasThumbnail) renderScore("score-thumbnail", result.thumbnail);

  el("reasons").replaceChildren(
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
      showMessage("Scanning this video", { loading: true });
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
      showMessage("Starting scan", { loading: true });
  }
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  videoId = tab ? videoIdFromUrl(tab.url || "") : null;
  tabId = tab ? tab.id : null;

  if (!videoId) {
    showMessage("Open a YouTube video or Short to scan it");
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

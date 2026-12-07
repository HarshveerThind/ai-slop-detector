// Listens while you watch. The first 20 seconds of the current video that you
// actually play (not ads, not paused, at normal speed) are kept in memory in
// this page, so a scan has the audio ready the moment you click. The clip only
// leaves the page when you click the extension, and it is dropped as soon as
// you move to another video. YouTube is a single page app, so this script
// stays alive across videos.

const RECORD_SECONDS = 20;
const TICK_MS = 1000;
const MIME_TYPE = "audio/webm;codecs=opus";

// what we know about the current video's audio:
// { videoId, video, recorder, stream, chunks, seconds, waiting, clip, failed, wanted }
let listen = null;

function videoIdFromUrl() {
  const url = new URL(location.href);
  if (url.pathname === "/watch") return url.searchParams.get("v");
  const shorts = url.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})/);
  return shorts ? shorts[1] : null;
}

function send(message) {
  // throws if the extension was reloaded and this script is left behind
  try {
    chrome.runtime.sendMessage(message).catch(() => {});
  } catch (e) {
    clearInterval(ticker);
    stopRecorder();
  }
}

function isVisible(video) {
  const box = video.getBoundingClientRect();
  return box.width > 0 && box.height > 0 && box.bottom > 0 && box.top < window.innerHeight;
}

function findActiveVideo() {
  // on Shorts several players exist at once, the active reel is the one on screen
  const reel = document.querySelector("ytd-reel-video-renderer[is-active] video");
  if (reel) return reel;
  const videos = [...document.querySelectorAll("video")].filter((v) => v.currentSrc && isVisible(v));
  return videos.find((v) => !v.paused) || videos[0] || document.querySelector("#movie_player video");
}

function adIsShowing(video) {
  const player = (video && video.closest(".html5-video-player")) || document.querySelector("#movie_player");
  return Boolean(player && player.classList.contains("ad-showing"));
}

// why we are not recording right now, or null when the video is playing normally
function waitingReason(video) {
  if (!video) return "no_video";
  if (adIsShowing(video)) return "ad";
  if (video.paused || video.ended) return "paused";
  if (video.playbackRate !== 1) return "speed"; // sped up audio would fool the voice check
  return null;
}

function stopRecorder() {
  if (!listen) return;
  const { recorder, stream } = listen;
  listen.recorder = null;
  listen.stream = null;
  if (recorder && recorder.state !== "inactive") recorder.stop();
  if (stream) stream.getTracks().forEach((track) => track.stop());
}

function resetFor(videoId) {
  const old = listen;
  stopRecorder();
  listen = videoId
    ? { videoId, video: null, chunks: [], seconds: 0, waiting: null, clip: null, failed: false, wanted: false }
    : null;
  if (old && old.wanted && !old.clip) send({ type: "voiceUnavailable", videoId: old.videoId });
}

function markFailed() {
  stopRecorder();
  listen.failed = true;
  if (listen.wanted) send({ type: "voiceUnavailable", videoId: listen.videoId });
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

function startRecorder(video) {
  const audioTracks = video.captureStream().getAudioTracks();
  if (audioTracks.length === 0) throw new Error("no audio tracks");
  const stream = new MediaStream(audioTracks);
  const recorder = new MediaRecorder(stream, { mimeType: MIME_TYPE });
  const session = listen;
  session.video = video;
  session.chunks = [];
  session.seconds = 0;
  session.recorder = recorder;
  session.stream = stream;

  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) session.chunks.push(event.data);
  };
  recorder.onerror = () => {
    if (listen === session) markFailed();
  };
  recorder.onstop = async () => {
    // only a finished 20 seconds becomes a clip, anything else was thrown away
    if (!session.finishing || listen !== session) return;
    const blob = new Blob(session.chunks, { type: "audio/webm" });
    session.chunks = [];
    if (blob.size === 0) {
      markFailed();
      return;
    }
    try {
      session.clip = { audioBase64: await blobToBase64(blob), mimeType: "audio/webm" };
    } catch (e) {
      markFailed();
      return;
    }
    if (session.wanted) send({ type: "clipReady", videoId: session.videoId, ...session.clip });
  };
  recorder.start(1000);
}

function tick() {
  const videoId = videoIdFromUrl();
  if (!listen || listen.videoId !== videoId) resetFor(videoId);
  if (!listen || listen.clip || listen.failed || listen.finishing) return;

  const video = findActiveVideo();
  // Shorts can swap the player element, a clip must come from one element
  if (listen.recorder && listen.video !== video) stopRecorder();

  listen.waiting = waitingReason(video);
  if (listen.waiting) {
    if (listen.recorder && listen.recorder.state === "recording") listen.recorder.pause();
  } else {
    try {
      if (!listen.recorder) startRecorder(video);
      else if (listen.recorder.state === "paused") listen.recorder.resume();
      else listen.seconds += 1;
    } catch (e) {
      markFailed();
      return;
    }
    if (listen.seconds >= RECORD_SECONDS) {
      listen.finishing = true;
      listen.recorder.stop();
      listen.stream.getTracks().forEach((track) => track.stop());
    }
  }

  if (listen.wanted) {
    send({ type: "voiceProgress", videoId, seconds: listen.seconds, waiting: listen.waiting });
  }
}

const ticker = setInterval(tick, TICK_MS);
tick();

// the background worker asks for the clip when you click the extension
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type !== "requestClip") return;
  if (!listen || listen.videoId !== message.videoId || listen.failed) {
    sendResponse({ status: "unavailable" });
  } else if (listen.clip) {
    sendResponse({ status: "ready", ...listen.clip });
  } else {
    // from now on, progress and the finished clip are sent without being asked
    listen.wanted = true;
    sendResponse({ status: "listening", seconds: listen.seconds, waiting: listen.waiting });
  }
});

document.addEventListener("yt-navigate-finish", () => {
  tick();
  send({ type: "navigated", videoId: videoIdFromUrl() });
});

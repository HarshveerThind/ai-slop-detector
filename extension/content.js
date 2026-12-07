// Listens while you watch. The first 20 seconds of the current video that you
// actually play (not ads, not paused, at normal speed) are kept in memory in
// this page, so a scan has the audio ready the moment you click. The clip only
// leaves the page when you click the extension, and it is dropped as soon as
// you move to another video. YouTube is a single page app, so this script
// stays alive across videos.
//
// The background worker also injects this file into YouTube tabs that were
// open before the extension was installed or updated, so everything is inside
// one function and the newest copy in a page retires any older one.

(() => {
  const RECORD_SECONDS = 20;
  const TICK_MS = 1000;
  const MIME_TYPE = "audio/webm;codecs=opus";
  const MAX_START_FAILURES = 10; // seconds of playback the audio may stay uncapturable
  const INSTANCE = `${Date.now()}-${Math.random().toString(36).slice(2)}`;

  // the page's DOM is shared by every copy of this script, old or new
  document.documentElement.dataset.aiSlopListener = INSTANCE;
  const superseded = () => document.documentElement.dataset.aiSlopListener !== INSTANCE;

  // what we know about the current video's audio:
  // { videoId, video, recorder, stream, chunks, seconds, waiting, clip, failed, wanted }
  let listen = null;
  let ticker = null;

  function log(...args) {
    console.debug("[AI Slop Detector]", ...args);
  }

  function videoIdFromUrl() {
    const url = new URL(location.href);
    if (url.pathname === "/watch") return url.searchParams.get("v");
    const shorts = url.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{11})/);
    return shorts ? shorts[1] : null;
  }

  function shutDown() {
    clearInterval(ticker);
    stopRecorder();
    listen = null;
  }

  function send(message) {
    // throws once the extension was reloaded and this copy is left behind
    try {
      chrome.runtime.sendMessage(message).catch(() => {});
    } catch (e) {
      shutDown();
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
    const main = document.querySelector("#movie_player video");
    if (main && main.currentSrc) return main;
    const videos = [...document.querySelectorAll("video")].filter((v) => v.currentSrc && isVisible(v));
    return videos.find((v) => !v.paused) || videos[0] || main;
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
    if (old && old.wanted && !old.clip) {
      send({ type: "voiceUnavailable", videoId: old.videoId, reason: "left" });
    }
  }

  function markFailed(why) {
    log("could not capture audio:", why);
    stopRecorder();
    listen.failed = true;
    if (listen.wanted) send({ type: "voiceUnavailable", videoId: listen.videoId, reason: "failed" });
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
    if (audioTracks.length === 0) throw new Error("the video has no audio track yet");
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
    recorder.onerror = (event) => {
      if (listen === session) markFailed(event.error || "recorder error");
    };
    recorder.onstop = async () => {
      // only a finished 20 seconds becomes a clip, anything else was thrown away
      if (!session.finishing || listen !== session) return;
      const blob = new Blob(session.chunks, { type: "audio/webm" });
      session.chunks = [];
      if (blob.size === 0) {
        markFailed("empty recording");
        return;
      }
      try {
        session.clip = { audioBase64: await blobToBase64(blob), mimeType: "audio/webm" };
      } catch (e) {
        markFailed(e);
        return;
      }
      log(`clip ready for ${session.videoId}, ${blob.size} bytes`);
      if (session.wanted) send({ type: "clipReady", videoId: session.videoId, ...session.clip });
    };
    recorder.start(1000);
    log(`listening to ${session.videoId}`);
  }

  function tick() {
    if (superseded()) {
      shutDown();
      return;
    }
    const videoId = videoIdFromUrl();
    if (!listen || listen.videoId !== videoId) resetFor(videoId);
    if (!listen || listen.clip || listen.failed || listen.finishing) return;

    const video = findActiveVideo();
    // Shorts can swap the player element, a clip must come from one element
    if (listen.recorder && listen.video !== video) {
      log("player changed, starting the clip again");
      stopRecorder();
    }

    listen.waiting = waitingReason(video);
    if (listen.waiting) {
      if (listen.recorder && listen.recorder.state === "recording") listen.recorder.pause();
    } else {
      try {
        if (!listen.recorder) startRecorder(video);
        else if (listen.recorder.state === "paused") listen.recorder.resume();
        else listen.seconds += 1;
      } catch (e) {
        // usually the player is not ready yet, try again on the next tick
        log("not recording yet:", e.message || e);
        stopRecorder();
        listen.startFailures = (listen.startFailures || 0) + 1;
        if (listen.startFailures >= MAX_START_FAILURES) {
          markFailed(e);
          return;
        }
      }
      if (listen.recorder && listen.seconds >= RECORD_SECONDS) {
        listen.finishing = true;
        listen.recorder.stop();
        listen.stream.getTracks().forEach((track) => track.stop());
      }
    }

    if (listen.wanted) {
      send({ type: "voiceProgress", videoId, seconds: listen.seconds, waiting: listen.waiting });
    }
  }

  // the background worker asks for the clip when you click the extension
  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type !== "requestClip" || superseded()) return;
    if (!listen || listen.videoId !== message.videoId) {
      sendResponse({ status: "unavailable", reason: "other_video" });
    } else if (listen.failed) {
      sendResponse({ status: "unavailable", reason: "failed" });
    } else if (listen.clip) {
      sendResponse({ status: "ready", ...listen.clip });
    } else {
      // from now on, progress and the finished clip are sent without being asked
      listen.wanted = true;
      sendResponse({ status: "listening", seconds: listen.seconds, waiting: listen.waiting });
    }
  });

  document.addEventListener("yt-navigate-finish", () => {
    if (superseded()) return;
    tick();
    send({ type: "navigated", videoId: videoIdFromUrl() });
  });

  ticker = setInterval(tick, TICK_MS);
  tick();
})();

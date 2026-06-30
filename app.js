const videoInput = document.getElementById("videoInput");
const labelInput = document.getElementById("labelInput");
const runInferenceButton = document.getElementById("runInferenceButton");
const defaultLabelsButton = document.getElementById("defaultLabelsButton");
const cameraButton = document.getElementById("cameraButton");
const video = document.getElementById("sourceVideo");
const canvas = document.getElementById("overlayCanvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const emptyState = document.getElementById("emptyState");
const playPause = document.getElementById("playPause");
const resetCount = document.getElementById("resetCount");
const timeline = document.getElementById("timeline");
const timeReadout = document.getElementById("timeReadout");
const pivotMode = document.getElementById("pivotMode");
const line1StartMode = document.getElementById("line1StartMode");
const line1EndMode = document.getElementById("line1EndMode");
const line2StartMode = document.getElementById("line2StartMode");
const line2EndMode = document.getElementById("line2EndMode");
const pivotStatus = document.getElementById("pivotStatus");
const line1Status = document.getElementById("line1Status");
const line2Status = document.getElementById("line2Status");
const labelStatus = document.getElementById("labelStatus");
const colorStatus = document.getElementById("colorStatus");
const colorTolerance = document.getElementById("colorTolerance");
const minArea = document.getElementById("minArea");
const countSensitivity = document.getElementById("countSensitivity");
const cooldownFrames = document.getElementById("cooldownFrames");
const confirmFrames = document.getElementById("confirmFrames");
const labelFps = document.getElementById("labelFps");
const timeLimit = document.getElementById("timeLimit");
const countValue = document.getElementById("countValue");
const confidenceValue = document.getElementById("confidenceValue");
const rateValue = document.getElementById("rateValue");
const systemMessage = document.getElementById("systemMessage");
const analyzeReport = document.getElementById("analyzeReport");
const reportSpeedChange = document.getElementById("reportSpeedChange");
const reportSpeedDecay = document.getElementById("reportSpeedDecay");
const reportRightStick = document.getElementById("reportRightStick");
const reportLeftStick = document.getElementById("reportLeftStick");
const reportTimeline = document.getElementById("reportTimeline");

const DEFAULT_GATE = {
  line1: { a: { x: 0.34, y: 0.38 }, b: { x: 0.43, y: 0.58 } },
  line2: { a: { x: 0.49, y: 0.38 }, b: { x: 0.57, y: 0.61 } },
  maxDistance: 0.28,
};

const state = {
  mode: "pivot",
  pivot: null,
  line1: { a: null, b: null },
  line2: { a: null, b: null },
  line1Direction: "below_to_above",
  line2Direction: "above_to_below",
  running: false,
  lastAngle: null,
  accumulatedDegrees: 0,
  count: 0,
  validFrames: 0,
  totalFrames: 0,
  lastCentroid: null,
  previousGray: null,
  startTime: null,
  liveMode: false,
  cameraStream: null,
  resultSent: false,
  frameIndex: 0,
  previousPoint: null,
  cycleState: "WAIT_LINE1",
  pendingLine1Frame: null,
  pendingLine2Frame: null,
  cooldownUntil: -1,
  validationFrames: [],
  lastCountFrame: null,
  yoloLabels: new Map(),
  yoloMaxFrame: 0,
  poseLabels: new Map(),
  poseMaxFrame: 0,
  poseSource: "",
  videoFileName: "",
  videoFile: null,
  yoloFrameOffset: 1,
};

videoInput.addEventListener("change", loadVideo);
labelInput.addEventListener("change", loadLabels);
runInferenceButton.addEventListener("click", runPoseInference);
defaultLabelsButton.addEventListener("click", loadDefaultLabels);
cameraButton.addEventListener("click", toggleCamera);
analyzeReport.addEventListener("click", updateTrainingReport);
playPause.addEventListener("click", togglePlayback);
resetCount.addEventListener("click", () => resetTracking(true));
timeline.addEventListener("input", seekVideo);
pivotMode.addEventListener("click", () => setMode("pivot"));
line1StartMode.addEventListener("click", () => setMode("line1a"));
line1EndMode.addEventListener("click", () => setMode("line1b"));
line2StartMode.addEventListener("click", () => setMode("line2a"));
line2EndMode.addEventListener("click", () => setMode("line2b"));
canvas.addEventListener("click", handleCanvasClick);
video.addEventListener("loadedmetadata", prepareCanvas);
video.addEventListener("play", () => {
  state.running = true;
  playPause.textContent = "Pause";
  requestAnimationFrame(processFrame);
});
video.addEventListener("pause", () => {
  state.running = false;
  playPause.textContent = "Play";
});
video.addEventListener("ended", () => {
  state.running = false;
  playPause.textContent = "Play";
  sendResult("video-ended");
});

function loadVideo(event) {
  const file = event.target.files[0];
  if (!file) return;

  stopCamera();
  if (video.src) URL.revokeObjectURL(video.src);
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  state.videoFileName = file.name;
  state.videoFile = file;
  state.liveMode = false;
  video.load();
  emptyState.style.display = "none";
  playPause.disabled = false;
  resetCount.disabled = false;
  timeline.disabled = false;
  state.pivot = null;
  state.line1 = { a: null, b: null };
  state.line2 = { a: null, b: null };
  clearLabels();
  updateCalibrationStatus();
  resetTracking(true);
  setMessage("Replay loaded with default gate lines. Click the foot center, press Reset, then play. Adjust lines only if needed.");
}

async function loadLabels(event) {
  const files = Array.from(event.target.files || []);
  if (!files.length) {
    clearLabels();
    updateCalibrationStatus();
    return;
  }

  const labels = new Map();
  let maxFrame = 0;
  for (const file of files) {
    const frame = frameNumberFromName(file.name);
    if (frame === null) continue;
    const detection = parseBestYoloDetection(await file.text());
    if (!detection) continue;
    labels.set(frame, detection);
    maxFrame = Math.max(maxFrame, frame);
  }

  applyLoadedLabels(labels, maxFrame, "manual");
}

async function loadDefaultLabels() {
  try {
    setMessage("Loading default pose labels from the local server...");
    const poseResponse = await fetch("/api/default-pose-labels");
    if (poseResponse.ok) {
      const payload = await poseResponse.json();
      const labels = new Map();
      let maxFrame = 0;
      for (const item of payload.detections || []) {
        if (!item || typeof item.frame !== "number" || !item.points) continue;
        labels.set(item.frame, item);
        maxFrame = Math.max(maxFrame, item.frame);
      }
      applyLoadedPoseLabels(labels, maxFrame, payload.displaySource || payload.source || "");
      return;
    }

    setMessage("Pose labels not found. Loading default YOLO box labels...");
    const boxResponse = await fetch("/api/default-labels");
    if (!boxResponse.ok) throw new Error(`HTTP ${boxResponse.status}`);
    const payload = await boxResponse.json();
    const labels = new Map();
    let maxFrame = 0;
    for (const item of payload.labels || []) {
      if (!item || typeof item.frame !== "number" || !item.detection) continue;
      labels.set(item.frame, item.detection);
      maxFrame = Math.max(maxFrame, item.frame);
    }
    applyLoadedLabels(labels, maxFrame, "default");
  } catch (error) {
    setMessage("Default labels could not load. Start server.py first, then open http://127.0.0.1:8001.");
  }
}

async function runPoseInference() {
  if (!state.videoFile) {
    setMessage("Load a replay first, then run pose inference.");
    return;
  }

  runInferenceButton.disabled = true;
  runInferenceButton.textContent = "Inferencing...";
  setMessage("Uploading video and running pose inference on the server. CPU can be slow; keep this page open.");
  try {
    const formData = new FormData();
    formData.append("video", state.videoFile, state.videoFile.name);
    const response = await fetch("/api/analyze-video", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);

    const labels = new Map();
    let maxFrame = 0;
    for (const item of payload.detections || []) {
      if (!item || typeof item.frame !== "number" || !item.points) continue;
      labels.set(item.frame, item);
      maxFrame = Math.max(maxFrame, item.frame);
    }
    applyLoadedPoseLabels(labels, maxFrame, payload.displaySource || payload.source || state.videoFileName, { silent: true });
    const fps = payload.elapsedSeconds && payload.frames ? (payload.frames / payload.elapsedSeconds).toFixed(1) : "?";
    setMessage(`Pose inference finished: ${labels.size} frames, ${payload.elapsedSeconds || "?"}s, about ${fps} FPS on server.`);
  } catch (error) {
    setMessage(`Pose inference failed: ${error.message}`);
  } finally {
    runInferenceButton.disabled = false;
    runInferenceButton.textContent = "Run Pose Inference";
  }
}

function applyLoadedLabels(labels, maxFrame, source) {
  state.poseLabels = new Map();
  state.poseMaxFrame = 0;
  state.yoloLabels = labels;
  state.yoloMaxFrame = maxFrame;
  state.line1Direction = "below_to_above";
  state.line2Direction = "above_to_below";
  state.yoloFrameOffset = labels.has(0) ? 0 : 1;
  resetTracking(false);
  updateCalibrationStatus();
  drawOverlay();
  const labelSource = source === "default" ? "default YOLO labels" : "YOLO labels";
  setMessage(labels.size ? `Loaded ${labelSource} for ${labels.size} frames. Press Reset, then play the replay.` : "No usable YOLO boxes were found.");
}

function applyLoadedPoseLabels(labels, maxFrame, source = "", options = {}) {
  state.yoloLabels = new Map();
  state.yoloMaxFrame = 0;
  state.poseLabels = labels;
  state.poseMaxFrame = maxFrame;
  state.poseSource = source;
  state.line1Direction = "above_to_below";
  state.line2Direction = "above_to_below";
  state.yoloFrameOffset = labels.has(0) ? 0 : 1;
  resetTracking(false);
  updateCalibrationStatus();
  drawOverlay();
  updateTrainingReport();
  if (!options.silent) {
    setMessage(labels.size ? `Loaded pose labels for ${labels.size} frames. Lines will follow stick and leg points during replay.` : "No usable pose keypoints were found.");
  }
}

function clearLabels() {
  state.yoloLabels = new Map();
  state.yoloMaxFrame = 0;
  state.poseLabels = new Map();
  state.poseMaxFrame = 0;
  state.poseSource = "";
  state.line1Direction = "below_to_above";
  state.line2Direction = "above_to_below";
  state.yoloFrameOffset = 1;
  if (labelInput) labelInput.value = "";
  updateTrainingReport();
}

function frameNumberFromName(name) {
  const stem = name.replace(/\.[^.]+$/, "");
  const explicit = stem.match(/(?:^|[_-])frame[_-]?(\d+)$/i);
  if (explicit) return Number(explicit[1]);
  const trailing = stem.match(/(\d+)$/);
  return trailing ? Number(trailing[1]) : null;
}

function parseBestYoloDetection(text) {
  let best = null;
  for (const rawLine of text.split(/\r?\n/)) {
    const parts = rawLine.trim().split(/\s+/).map(Number);
    if (parts.length < 5 || parts.some((value) => Number.isNaN(value))) continue;
    const [, x, y, width, height, confidence = 1] = parts;
    if (!best || confidence > best.confidence) {
      best = { x, y, width, height, confidence };
    }
  }
  return best;
}

async function toggleCamera() {
  if (state.cameraStream) {
    stopCamera();
    setMessage("Camera closed.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 60, min: 30 },
      },
      audio: false,
    });
    if (video.src) URL.revokeObjectURL(video.src);
    video.removeAttribute("src");
    video.srcObject = stream;
    state.cameraStream = stream;
    state.liveMode = true;
    cameraButton.textContent = "Close Camera";
    emptyState.style.display = "none";
    playPause.disabled = false;
    resetCount.disabled = false;
    timeline.disabled = true;
    await video.play();
    resetTracking(true);
    setMessage("Camera mode is running. Click the foot center and press Reset when the attempt starts.");
  } catch (error) {
    setMessage("Camera could not be opened. Use localhost or HTTPS if you test camera mode later.");
  }
}

function stopCamera() {
  if (!state.cameraStream) return;
  for (const track of state.cameraStream.getTracks()) track.stop();
  state.cameraStream = null;
  state.liveMode = false;
  cameraButton.textContent = "Camera Mode";
}

function prepareCanvas() {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  applyDefaultGateLines();
  fitMediaToStage();
  updateTimeReadout();
  updateCalibrationStatus();
  drawOverlay();
}

function applyDefaultGateLines() {
  if (!canvas.width || !canvas.height) return;
  if (!state.line1.a || !state.line1.b) {
    state.line1 = normalizedLineToCanvas(DEFAULT_GATE.line1);
  }
  if (!state.line2.a || !state.line2.b) {
    state.line2 = normalizedLineToCanvas(DEFAULT_GATE.line2);
  }
  countSensitivity.value = String(Math.round(DEFAULT_GATE.maxDistance * Math.max(canvas.width, canvas.height)));
}

function normalizedLineToCanvas(line) {
  return {
    a: { x: line.a.x * canvas.width, y: line.a.y * canvas.height },
    b: { x: line.b.x * canvas.width, y: line.b.y * canvas.height },
  };
}

function fitMediaToStage() {
  const wrap = canvas.parentElement.getBoundingClientRect();
  const ratio = Math.min(wrap.width / video.videoWidth, wrap.height / video.videoHeight);
  const width = Math.max(1, Math.floor(video.videoWidth * ratio));
  const height = Math.max(1, Math.floor(video.videoHeight * ratio));
  for (const el of [video, canvas]) {
    el.style.width = `${width}px`;
    el.style.height = `${height}px`;
  }
}

window.addEventListener("resize", () => {
  if (video.videoWidth) fitMediaToStage();
});

function togglePlayback() {
  if (video.paused) {
    if (!state.yoloLabels.size && !state.pivot) {
      setMessage("Count will stay 0 until YOLO labels are loaded or a foot center is set for motion tracking.");
    }
    if (state.startTime === null) state.startTime = video.currentTime;
    video.play();
  } else {
    video.pause();
  }
}

function seekVideo() {
  if (state.liveMode || !video.duration) return;
  video.currentTime = (Number(timeline.value) / 1000) * video.duration;
  resetTracking(false);
  drawOverlay();
}

function setMode(mode) {
  state.mode = mode;
  for (const [button, value] of [
    [pivotMode, "pivot"],
    [line1StartMode, "line1a"],
    [line1EndMode, "line1b"],
    [line2StartMode, "line2a"],
    [line2EndMode, "line2b"],
  ]) {
    button.classList.toggle("active", mode === value);
  }
  const labels = {
    pivot: "Click the foot/loop center. This helps the motion detector focus near the player.",
    line1a: "Click the start point of gate line 1.",
    line1b: "Click the end point of gate line 1.",
    line2a: "Click the start point of gate line 2.",
    line2b: "Click the end point of gate line 2.",
  };
  setMessage(labels[mode]);
}

function handleCanvasClick(event) {
  if (!video.videoWidth) return;
  drawVideoFrame();
  const point = eventToVideoPoint(event);
  if (state.mode === "pivot") {
    state.pivot = point;
    resetTracking(false);
  } else if (state.mode === "line1a") {
    state.line1.a = point;
  } else if (state.mode === "line1b") {
    state.line1.b = point;
  } else if (state.mode === "line2a") {
    state.line2.a = point;
  } else if (state.mode === "line2b") {
    state.line2.b = point;
  }
  updateCalibrationStatus();
  drawOverlay();
  setMessage("Calibration point set. Press Reset at the attempt start, then play the replay.");
}

function eventToVideoPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: clamp(Math.round(((event.clientX - rect.left) / rect.width) * canvas.width), 0, canvas.width - 1),
    y: clamp(Math.round(((event.clientY - rect.top) / rect.height) * canvas.height), 0, canvas.height - 1),
  };
}

function processFrame() {
  if (!state.running) return;

  state.frameIndex += 1;
  drawVideoFrame();
  if (state.poseLabels.size || state.yoloLabels.size || state.pivot) {
    trackAndCount();
  } else {
    primeMotionBuffer();
    drawOverlay();
  }

  updateTimeReadout();
  const limit = Number(timeLimit.value || 60);
  if (state.startTime !== null && video.currentTime - state.startTime >= limit) {
    video.pause();
    setMessage(`Reached the ${limit}s limit. Counting stopped.`);
    sendResult("time-limit");
    return;
  }
  requestAnimationFrame(processFrame);
}

function drawVideoFrame() {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
}

function trackAndCount() {
  const found = getPosePointForCurrentFrame() || getYoloPointForCurrentFrame() || findBrowserMotionPoint();

  state.totalFrames += 1;
  if (found) {
    state.validFrames += 1;
    state.lastCentroid = found;
    updateGateCounter(found);
    setMessage(`${trackingSourceName(found)}. Cycle state: ${state.cycleState}.`);
  } else {
    setMessage(state.poseLabels.size || state.yoloLabels.size ? "No label for this replay frame." : "No diabolo-shaped fast motion found yet. Try lowering motion threshold or setting the foot center again.");
  }

  drawOverlay(found);
  updateScore();
}

function trackingSourceName(found) {
  if (found.fromPose) return "Pose replay";
  if (found.fromYolo) return "YOLO replay";
  return "Motion tracking";
}

function findBrowserMotionPoint() {
  if (!state.pivot) return null;
  const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return findMotionShapeCandidate(image);
}

function getYoloPointForCurrentFrame() {
  if (!state.yoloLabels.size || !video.duration || !canvas.width || !canvas.height) return null;
  const fps = Math.max(1, Number(labelFps.value || 30));
  const frame = Math.round(video.currentTime * fps) + state.yoloFrameOffset;
  const detection = nearestLabelDetection(frame, 3);
  if (!detection) return null;
  return {
    x: detection.x * canvas.width,
    y: detection.y * canvas.height,
    width: detection.width * canvas.width,
    height: detection.height * canvas.height,
    area: detection.width * detection.height * canvas.width * canvas.height,
    score: detection.confidence,
    fromYolo: true,
  };
}

function getPosePointForCurrentFrame() {
  if (!state.poseLabels.size || !video.duration || !canvas.width || !canvas.height) return null;
  const fps = Math.max(1, Number(labelFps.value || 30));
  const frame = Math.round(video.currentTime * fps) + state.yoloFrameOffset;
  const record = nearestPoseRecord(frame, 3);
  if (!record || !record.points || !record.points.diabolo) return null;
  updateGateLinesFromPose(record);
  const point = record.points.diabolo;
  const box = record.box || { width: 0.08, height: 0.08 };
  return {
    x: point.x * canvas.width,
    y: point.y * canvas.height,
    width: Math.max(16, (box.width || 0.08) * canvas.width),
    height: Math.max(16, (box.height || 0.08) * canvas.height),
    area: Math.max(1, (box.width || 0.08) * (box.height || 0.08) * canvas.width * canvas.height),
    score: record.confidence || point.confidence || 1,
    keypoints: record.points,
    fromPose: true,
  };
}

function nearestPoseRecord(frame, radius) {
  if (state.poseLabels.has(frame)) return state.poseLabels.get(frame);
  for (let delta = 1; delta <= radius; delta += 1) {
    if (state.poseLabels.has(frame - delta)) return state.poseLabels.get(frame - delta);
    if (state.poseLabels.has(frame + delta)) return state.poseLabels.get(frame + delta);
  }
  return null;
}

function updateGateLinesFromPose(record) {
  const points = record.points || {};
  const leftStick = normalizedPosePoint(points.left_stick);
  const rightStick = normalizedPosePoint(points.right_stick);
  const leftLeg = normalizedPosePoint(points.left_side_leg);
  const rightLeg = normalizedPosePoint(points.right_side_leg);
  if (leftStick && leftLeg) {
    state.line1 = { a: leftStick, b: leftLeg };
  }
  if (rightStick && rightLeg) {
    state.line2 = { a: rightStick, b: rightLeg };
  }
}

function normalizedPosePoint(point) {
  if (!point) return null;
  return { x: point.x * canvas.width, y: point.y * canvas.height };
}

function nearestLabelDetection(frame, radius) {
  if (state.yoloLabels.has(frame)) return state.yoloLabels.get(frame);
  for (let delta = 1; delta <= radius; delta += 1) {
    if (state.yoloLabels.has(frame - delta)) return state.yoloLabels.get(frame - delta);
    if (state.yoloLabels.has(frame + delta)) return state.yoloLabels.get(frame + delta);
  }
  return null;
}

function primeMotionBuffer() {
  const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
  state.previousGray = toGray(image.data);
}

function findMotionShapeCandidate(image) {
  const gray = toGray(image.data);
  if (!state.previousGray) {
    state.previousGray = gray;
    return null;
  }

  const step = 4;
  const gridW = Math.ceil(canvas.width / step);
  const gridH = Math.ceil(canvas.height / step);
  const active = new Uint8Array(gridW * gridH);
  const threshold = Number(colorTolerance.value);
  const minBlobArea = Number(minArea.value);
  const maxRadius = Math.min(canvas.width, canvas.height) * 0.48;
  const minRadius = Math.min(canvas.width, canvas.height) * 0.04;

  for (let gy = 0; gy < gridH; gy += 1) {
    for (let gx = 0; gx < gridW; gx += 1) {
      const x = Math.min(canvas.width - 1, gx * step);
      const y = Math.min(canvas.height - 1, gy * step);
      const i = y * canvas.width + x;
      const dx = x - state.pivot.x;
      const dy = y - state.pivot.y;
      const radius = Math.hypot(dx, dy);
      if (radius < minRadius || radius > maxRadius) continue;
      if (Math.abs(gray[i] - state.previousGray[i]) >= threshold) {
        active[gy * gridW + gx] = 1;
      }
    }
  }

  const best = findBestBlob(active, gridW, gridH, step, minBlobArea);
  state.previousGray = gray;
  return best;
}

function findBestBlob(active, gridW, gridH, step, minBlobArea) {
  const visited = new Uint8Array(active.length);
  let best = null;
  let bestScore = 0;

  for (let start = 0; start < active.length; start += 1) {
    if (!active[start] || visited[start]) continue;

    const stack = [start];
    visited[start] = 1;
    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    while (stack.length) {
      const idx = stack.pop();
      const gx = idx % gridW;
      const gy = Math.floor(idx / gridW);
      const x = gx * step;
      const y = gy * step;
      area += 1;
      sumX += x;
      sumY += y;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);

      for (const next of [idx - 1, idx + 1, idx - gridW, idx + gridW]) {
        if (next < 0 || next >= active.length || visited[next] || !active[next]) continue;
        const nx = next % gridW;
        if (Math.abs(nx - gx) > 1) continue;
        visited[next] = 1;
        stack.push(next);
      }
    }

    if (area < minBlobArea) continue;

    const width = Math.max(step, maxX - minX + step);
    const height = Math.max(step, maxY - minY + step);
    const aspect = Math.max(width, height) / Math.max(1, Math.min(width, height));
    const fill = area / ((width / step) * (height / step));
    if (aspect > 3.2 || fill < 0.12) continue;

    const x = sumX / area;
    const y = sumY / area;
    const pivotDistance = Math.hypot(x - state.pivot.x, y - state.pivot.y);
    const continuity = state.lastCentroid ? Math.max(0, 1 - Math.hypot(x - state.lastCentroid.x, y - state.lastCentroid.y) / 180) : 0.35;
    const compactness = 1 / aspect;
    const sizeScore = Math.min(1, area / (minBlobArea * 5));
    const distanceScore = Math.min(1, pivotDistance / 80);
    const score = area * (0.6 + compactness) * (0.5 + continuity) * (0.5 + sizeScore) * distanceScore;

    if (score > bestScore) {
      bestScore = score;
      best = { x, y, area, width, height, score };
    }
  }

  return best;
}

function toGray(data) {
  const gray = new Uint8ClampedArray(canvas.width * canvas.height);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    gray[p] = (data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114) | 0;
  }
  return gray;
}

function updateGateCounter(point) {
  if (!gateReady()) {
    state.previousPoint = point;
    return;
  }

  if (state.frameIndex <= state.cooldownUntil) {
    state.previousPoint = point;
    return;
  }

  if (state.cycleState === "VALIDATE") {
    state.validationFrames.push(point);
    const groundY = canvas.height * 0.92;
    const fallen = state.validationFrames.some((candidate) => candidate.y >= groundY);
    if (fallen) {
      resetCycleState();
    } else if (state.validationFrames.length >= Number(confirmFrames.value)) {
      state.count += 1;
      state.lastCountFrame = state.frameIndex;
      state.cooldownUntil = state.frameIndex + Number(cooldownFrames.value);
      resetCycleState();
    }
    state.previousPoint = point;
    return;
  }

  if (!state.previousPoint) {
    state.previousPoint = point;
    return;
  }

  if (state.cycleState === "WAIT_LINE1" && crossedLine(state.previousPoint, point, state.line1.a, state.line1.b, state.line1Direction)) {
    state.pendingLine1Frame = state.frameIndex;
    state.cycleState = "WAIT_LINE2";
  } else if (state.cycleState === "WAIT_LINE2" && crossedLine(state.previousPoint, point, state.line2.a, state.line2.b, state.line2Direction)) {
    state.pendingLine2Frame = state.frameIndex;
    state.validationFrames = [];
    state.cycleState = "VALIDATE";
  }

  state.previousPoint = point;
}

function resetCycleState() {
  state.cycleState = "WAIT_LINE1";
  state.pendingLine1Frame = null;
  state.pendingLine2Frame = null;
  state.validationFrames = [];
}

function gateReady() {
  return state.line1.a && state.line1.b && state.line2.a && state.line2.b;
}

function crossedLine(prev, curr, a, b, direction) {
  const movement = Math.hypot(curr.x - prev.x, curr.y - prev.y) / Math.max(canvas.width, canvas.height);
  if (movement < 0.006) return false;
  const maxDistance = Number(countSensitivity.value);
  if (distanceToSegment(curr, a, b) > maxDistance) return false;
  const prevSide = sideOfLine(prev, a, b);
  const currSide = sideOfLine(curr, a, b);
  if (direction === "below_to_above") return prevSide > 0 && currSide < 0;
  return prevSide < 0 && currSide > 0;
}

function sideOfLine(point, a, b) {
  return (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
}

function distanceToSegment(point, a, b) {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const wx = point.x - a.x;
  const wy = point.y - a.y;
  const lenSq = vx * vx + vy * vy;
  if (!lenSq) return Math.hypot(point.x - a.x, point.y - a.y);
  const t = clamp((wx * vx + wy * vy) / lenSq, 0, 1);
  const px = a.x + t * vx;
  const py = a.y + t * vy;
  return Math.hypot(point.x - px, point.y - py);
}

function drawOverlay(found = state.lastCentroid) {
  if (!video.videoWidth) return;
  if (video.paused || video.ended) drawVideoFrame();

  ctx.save();
  ctx.lineWidth = Math.max(2, canvas.width / 480);
  ctx.font = `${Math.max(14, canvas.width / 45)}px Segoe UI, sans-serif`;

  if (state.pivot) {
    ctx.strokeStyle = "#12d8ad";
    ctx.fillStyle = "#12d8ad";
    ctx.beginPath();
    ctx.arc(state.pivot.x, state.pivot.y, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(state.pivot.x - 16, state.pivot.y);
    ctx.lineTo(state.pivot.x + 16, state.pivot.y);
    ctx.moveTo(state.pivot.x, state.pivot.y - 16);
    ctx.lineTo(state.pivot.x, state.pivot.y + 16);
    ctx.stroke();
  }

  drawGateLine(state.line1, "#ff4d4d", "L1");
  drawGateLine(state.line2, "#ff4d4d", "L2");

  if (found) {
    ctx.strokeStyle = "#ffd166";
    ctx.fillStyle = "#ffd166";
    ctx.beginPath();
    ctx.ellipse(found.x, found.y, Math.max(10, found.width / 2), Math.max(10, found.height / 2), 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillText("diabolo", found.x + 14, found.y - 10);
    if (state.pivot) {
      ctx.beginPath();
      ctx.moveTo(state.pivot.x, state.pivot.y);
      ctx.lineTo(found.x, found.y);
      ctx.stroke();
    }
    if (found.keypoints) {
      drawPoseKeypoints(found.keypoints);
    }
  }

  ctx.fillStyle = "rgba(16, 35, 31, 0.78)";
  ctx.fillRect(14, 14, 190, 70);
  ctx.fillStyle = "#fff";
  ctx.fillText(`Count ${state.count}`, 28, 44);
  ctx.fillText(formatTime(video.currentTime), 28, 74);
  if (state.lastCountFrame && state.frameIndex - state.lastCountFrame < 12) {
    ctx.fillStyle = "#ffd166";
    ctx.fillText("+1", 148, 44);
  }
  ctx.restore();
}

function drawPoseKeypoints(points) {
  const styles = {
    diabolo: "#ffd166",
    right_stick: "#6ee7ff",
    left_stick: "#9cff6e",
    left_side_leg: "#c084fc",
    right_side_leg: "#fca5a5",
  };
  for (const [name, point] of Object.entries(points)) {
    if (!point) continue;
    const x = point.x * canvas.width;
    const y = point.y * canvas.height;
    ctx.fillStyle = styles[name] || "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillText(name.replaceAll("_", " "), x + 7, y - 7);
  }
}

function drawGateLine(line, color, label) {
  if (!line.a || !line.b) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(line.a.x, line.a.y);
  ctx.lineTo(line.b.x, line.b.y);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(line.a.x, line.a.y, 5, 0, Math.PI * 2);
  ctx.arc(line.b.x, line.b.y, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillText(label, line.a.x + 8, line.a.y - 8);
}

function resetTracking(resetStart = true) {
  state.lastAngle = null;
  state.accumulatedDegrees = 0;
  state.count = 0;
  state.validFrames = 0;
  state.totalFrames = 0;
  state.lastCentroid = null;
  state.previousGray = null;
  state.resultSent = false;
  state.frameIndex = 0;
  state.previousPoint = null;
  resetCycleState();
  state.cooldownUntil = -1;
  state.lastCountFrame = null;
  if (resetStart) state.startTime = video.currentTime || 0;
  updateScore();
  updateTimeReadout();
  if (video.videoWidth) drawOverlay(null);
}

function updateCalibrationStatus() {
  pivotStatus.textContent = state.pivot ? `${Math.round(state.pivot.x)}, ${Math.round(state.pivot.y)}` : "Not set";
  line1Status.textContent = state.line1.a && state.line1.b ? `${formatPoint(state.line1.a)} -> ${formatPoint(state.line1.b)}` : "Not set";
  line2Status.textContent = state.line2.a && state.line2.b ? `${formatPoint(state.line2.a)} -> ${formatPoint(state.line2.b)}` : "Not set";
  if (state.poseLabels.size) {
    const source = poseSourceName();
    labelStatus.textContent = `Pose ${state.poseLabels.size} frames${source ? ` (${source})` : ""}`;
  } else {
    labelStatus.textContent = state.yoloLabels.size ? `${state.yoloLabels.size} frames, max ${state.yoloMaxFrame}` : "Not loaded";
  }
  colorStatus.textContent = "Auto motion + shape";
}

function formatPoint(point) {
  return `${(point.x / canvas.width).toFixed(2)},${(point.y / canvas.height).toFixed(2)}`;
}

function updateScore() {
  countValue.textContent = String(state.count);
  const confidence = state.totalFrames ? Math.round((state.validFrames / state.totalFrames) * 100) : 0;
  confidenceValue.textContent = `Lock ${confidence}%`;
  const elapsed = state.startTime === null ? 0 : Math.max(0, video.currentTime - state.startTime);
  const rate = elapsed > 0 ? state.count / elapsed : 0;
  rateValue.textContent = `${rate.toFixed(1)} loops/s`;
}

function updateTrainingReport() {
  if (!state.poseLabels.size) {
    reportSpeedChange.textContent = "--";
    reportSpeedDecay.textContent = "--";
    reportRightStick.textContent = "--";
    reportLeftStick.textContent = "--";
    reportTimeline.innerHTML = `<small>Load pose labels first.</small>`;
    return;
  }

  if (!poseMatchesLoadedVideo()) {
    reportSpeedChange.textContent = "--";
    reportSpeedDecay.textContent = "--";
    reportRightStick.textContent = "--";
    reportLeftStick.textContent = "--";
    reportTimeline.innerHTML = `<small>Pose labels do not match this replay. Run pose prediction for the new video first.</small>`;
    setMessage(`Loaded pose labels are for ${poseSourceName() || "another video"}. Run tools\\predict_pose.py for ${state.videoFileName || "this replay"}.`);
    return;
  }

  const records = Array.from(state.poseLabels.values()).sort((a, b) => a.frame - b.frame);
  const fps = Math.max(1, Number(labelFps.value || 30));
  const duration = video.duration || (records.at(-1).frame / fps);
  const events = countPoseEvents(records, fps);
  const timelineRows = buildTrainingTimeline(records, events, fps, duration, 5);
  const summary = summarizeTraining(records, events, fps, duration, timelineRows);

  reportSpeedChange.textContent = `${formatSigned(summary.speedChangePct)}%`;
  reportSpeedDecay.textContent = `${summary.speedDecayPct.toFixed(1)}%`;
  reportRightStick.textContent = `${summary.rightTrend} (${formatSigned(summary.rightSlope, 4)} y/s)`;
  reportLeftStick.textContent = `${summary.leftTrend} (${formatSigned(summary.leftSlope, 4)} y/s)`;
  reportTimeline.innerHTML = timelineRows.map(renderTimelineRow).join("");
  setMessage(`Training report updated. Count ${events.length}, average ${summary.averageSpeed.toFixed(2)} loops/s.`);
}

function poseMatchesLoadedVideo() {
  if (!state.videoFileName || !state.poseSource) return true;
  return poseSourceName().toLowerCase() === state.videoFileName.toLowerCase();
}

function poseSourceName() {
  if (!state.poseSource) return "";
  return state.poseSource.replaceAll("\\", "/").split("/").pop();
}

function countPoseEvents(records, fps) {
  let reportState = "WAIT_LINE1";
  let previous = null;
  let pendingLine1 = null;
  let pendingLine2 = null;
  let cooldownUntil = -1;
  let validation = [];
  const events = [];

  for (const record of records) {
    const frame = record.frame;
    const diabolo = normalizedPoint(record.points.diabolo);
    const line1a = normalizedPoint(record.points.left_stick);
    const line1b = normalizedPoint(record.points.left_side_leg);
    const line2a = normalizedPoint(record.points.right_stick);
    const line2b = normalizedPoint(record.points.right_side_leg);

    if (frame <= cooldownUntil) {
      previous = diabolo;
      continue;
    }

    if (reportState === "VALIDATE") {
      validation.push(diabolo);
      const fallen = validation.some((candidate) => candidate.y >= 0.92);
      if (fallen) {
        reportState = "WAIT_LINE1";
        validation = [];
      } else if (validation.length >= Number(confirmFrames.value || 3)) {
        events.push({
          count: events.length + 1,
          leftFrame: pendingLine1 || frame,
          rightFrame: pendingLine2 || frame,
          frame,
          time: frame / fps,
        });
        cooldownUntil = frame + Number(cooldownFrames.value || 4);
        reportState = "WAIT_LINE1";
        validation = [];
      }
      previous = diabolo;
      continue;
    }

    if (!previous) {
      previous = diabolo;
      continue;
    }

    if (reportState === "WAIT_LINE1" && crossedNormalized(previous, diabolo, line1a, line1b, "above_to_below")) {
      pendingLine1 = frame;
      reportState = "WAIT_LINE2";
    } else if (reportState === "WAIT_LINE2" && crossedNormalized(previous, diabolo, line2a, line2b, "above_to_below")) {
      pendingLine2 = frame;
      validation = [];
      reportState = "VALIDATE";
    }
    previous = diabolo;
  }
  return events;
}

function crossedNormalized(previous, current, a, b, direction) {
  const movement = Math.hypot(current.x - previous.x, current.y - previous.y);
  if (movement < 0.006) return false;
  if (distanceToSegment(current, a, b) > Number(countSensitivity.value) / Math.max(canvas.width || 618, canvas.height || 600)) return false;
  const prevSide = sideOfLine(previous, a, b);
  const currSide = sideOfLine(current, a, b);
  if (direction === "above_to_below") return prevSide < 0 && currSide > 0;
  return prevSide > 0 && currSide < 0;
}

function buildTrainingTimeline(records, events, fps, duration, windowSeconds) {
  const rows = [];
  let baselineRightY = null;
  let baselineLeftY = null;
  for (let start = 0; start < duration; start += windowSeconds) {
    const end = Math.min(duration, start + windowSeconds);
    const windowRecords = records.filter((record) => {
      const time = record.frame / fps;
      return time >= start && time < end;
    });
    const windowEvents = events.filter((event) => event.time >= start && event.time < end);
    const rightY = windowRecords.map((record) => record.points.right_stick.y);
    const leftY = windowRecords.map((record) => record.points.left_stick.y);
    const rightAvg = average(rightY);
    const leftAvg = average(leftY);
    if (baselineRightY === null) baselineRightY = rightAvg;
    if (baselineLeftY === null) baselineLeftY = leftAvg;
    rows.push({
      start,
      end,
      count: windowEvents.length,
      loopsPerSecond: windowEvents.length / Math.max(0.001, end - start),
      rightY: rightAvg,
      leftY: leftAvg,
      rightChange: rightAvg - baselineRightY,
      leftChange: leftAvg - baselineLeftY,
    });
  }
  return rows;
}

function summarizeTraining(records, events, fps, duration, rows) {
  const middle = Math.max(1, Math.floor(rows.length / 2));
  const firstSpeed = average(rows.slice(0, middle).map((row) => row.loopsPerSecond));
  const secondSpeed = average(rows.slice(middle).map((row) => row.loopsPerSecond));
  const speedChangePct = firstSpeed ? ((secondSpeed - firstSpeed) / firstSpeed) * 100 : 0;
  const rightSamples = records.map((record) => [record.frame / fps, record.points.right_stick.y]);
  const leftSamples = records.map((record) => [record.frame / fps, record.points.left_stick.y]);
  const rightSlope = linearSlope(rightSamples);
  const leftSlope = linearSlope(leftSamples);
  return {
    averageSpeed: events.length / Math.max(0.001, duration),
    speedChangePct,
    speedDecayPct: Math.max(0, -speedChangePct),
    rightSlope,
    leftSlope,
    rightTrend: trendText(rightSlope),
    leftTrend: trendText(leftSlope),
  };
}

function renderTimelineRow(row) {
  const rightText = `R ${row.rightY.toFixed(3)} (${formatSigned(row.rightChange, 3)})`;
  const leftText = `L ${row.leftY.toFixed(3)} (${formatSigned(row.leftChange, 3)})`;
  return `
    <div class="timeline-row">
      <strong>${row.start.toFixed(0)}-${row.end.toFixed(0)}s</strong>
      <span>${row.count}</span>
      <span>${row.loopsPerSecond.toFixed(2)}/s</span>
      <small>${rightText}<br />${leftText}</small>
    </div>
  `;
}

function normalizedPoint(point) {
  return { x: point.x, y: point.y };
}

function average(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function linearSlope(samples) {
  if (samples.length < 2) return 0;
  const avgX = average(samples.map((sample) => sample[0]));
  const avgY = average(samples.map((sample) => sample[1]));
  const denom = samples.reduce((sum, sample) => sum + (sample[0] - avgX) ** 2, 0);
  if (!denom) return 0;
  return samples.reduce((sum, sample) => sum + (sample[0] - avgX) * (sample[1] - avgY), 0) / denom;
}

function trendText(slope) {
  if (slope > 0.003) return "lower";
  if (slope < -0.003) return "higher";
  return "stable";
}

function formatSigned(value, digits = 1) {
  const fixed = value.toFixed(digits);
  return value > 0 ? `+${fixed}` : fixed;
}

async function sendResult(reason) {
  if (state.resultSent) return;
  state.resultSent = true;

  const endpoint = window.DIABOLO_RESULT_ENDPOINT;
  if (!endpoint) return;

  const elapsed = state.startTime === null ? 0 : Math.max(0, video.currentTime - state.startTime);
  const confidence = state.totalFrames ? state.validFrames / state.totalFrames : 0;
  const payload = {
    reason,
    count: state.count,
    elapsedSeconds: Number(elapsed.toFixed(3)),
    confidence: Number(confidence.toFixed(3)),
    capturedAt: new Date().toISOString(),
    mode: state.liveMode ? "camera" : "video",
  };

  try {
    await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive: true,
    });
  } catch (error) {
    state.resultSent = false;
    setMessage("Local result is ready, but server upload failed.");
  }
}

function updateTimeReadout() {
  if (state.liveMode) {
    const elapsed = state.startTime === null ? 0 : Math.max(0, video.currentTime - state.startTime);
    timeReadout.textContent = `${formatTime(elapsed)} / LIVE`;
    return;
  }
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  timeReadout.textContent = `${formatTime(video.currentTime || 0)} / ${formatTime(duration)}`;
  if (duration) timeline.value = String(Math.round((video.currentTime / duration) * 1000));
}

function formatTime(seconds) {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

function setMessage(message) {
  systemMessage.textContent = message;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

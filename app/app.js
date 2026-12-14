const byId = id => document.getElementById(id);
const video = document.querySelector("video");
const cameraDevice = byId("cameraDevice");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");
const text = byId("text");
const cursor = byId("cursor");
const feedback = byId("feedback");
const startScreen = byId("startScreen");
const modelChoice = byId("modelChoice");
let language = localStorage.getItem("language") === "en" ? "en" : "ar";
let stream, audio, session, target, targetStart, lastSeen, lockPoint;
let revision = 0, blockedUntil = 0, clearUntil = 0;
const DWELL_MS = 550;
let mode = "forest", statusKey = "loading", feedbackKey = "";
let cameraListLoaded = false;
const phrases = {
  startTitle: ["ابدأ رحلتك مع لغة الإشارة", "Start signing with confidence"],
  startSubtitle: ["اختر نموذج التعرّف والكاميرا، ثم ابدأ الترجمة مباشرة.", "Choose a recognition model and camera, then start translating."],
  startEyebrow: ["مترجم لغة الإشارة", "SIGN LANGUAGE TRANSLATOR"],
  modelLabel: ["اختر النموذج", "Choose model"],
  cameraLabel: ["اختر الكاميرا", "Choose camera"], loadCameras: ["السماح بالكاميرات", "Allow cameras"],
  cameraPermission: ["اسمح باستخدام الكاميرا لعرض أسمائها", "Allow camera access to show camera names"],
  cameraReady: ["تم تحميل الكاميرات", "Cameras loaded"], cameraMissing: ["لم يتم العثور على كاميرا", "No camera found"],
  forestModel: ["الغابة العشوائية (v2)", "Random Forest (v2)"], imageModel: ["MobileNetV2", "MobileNetV2"],
  cameraSource: ["مصدر الكاميرا", "Camera source"],
  space: ["مسافة", "Space"], remove: ["حذف حرف", "Delete"], clear: ["مسح الكل", "Clear all"],
  confirm: ["تأكيد المسح", "Confirm clear"],
  speak: ["تحدث", "Speak"], restart: ["إعادة التشغيل", "Restart"],
  start: ["ابدأ", "Start"], loading: ["جارٍ تشغيل الكاميرا…", "Starting camera…"],
  idle: ["هجّئ في الوسط أو ثبّت السبابة فوق زر", "Sign in the center or hold your index finger over a control"],
  signing: ["ثبّت الحرف في الوسط", "Hold your sign in the center"],
  hover: ["ثبّت السبابة حتى تكتمل الدائرة", "Hold your index finger until the ring fills"],
  error: ["تحقق من إذن الكاميرا وأعد التشغيل", "Check camera access and restart"],
  failure: ["تعذّرت المعالجة، أعد تشغيل الكاميرا", "Processing failed. Restart the camera"],
  limit: ["بلغ النص 500 محرف", "500 character limit reached"],
  placeholder: ["ستظهر الحروف هنا", "Your letters appear here"],
  preparing: ["جارٍ تجهيز الصوت…", "Preparing audio…"],
  playing: ["تم تشغيل الصوت", "Playing audio"],
  failed: ["تعذّر تشغيل الصوت", "Audio unavailable"]
};
const tr = key => phrases[key][language === "ar" ? 0 : 1];
function showStatus(key) {
  statusKey = key;
  byId("status").textContent = tr(key);
}
function notify(key) {
  feedbackKey = key;
  feedback.textContent = key ? tr(key) : "";
}
function translate() {
  document.documentElement.lang = language;
  document.documentElement.dir = language === "ar" ? "rtl" : "ltr";
  const languageLabel = language === "ar" ? "English" : "العربية";
  byId("language").textContent = languageLabel;
  byId("languageMain").textContent = languageLabel;
  cameraDevice.setAttribute("aria-label", tr("cameraSource"));
  byId("modelLabel").textContent = tr("modelLabel");
  byId("cameraLabel").textContent = tr("cameraLabel");
  byId("startEyebrow").textContent = tr("startEyebrow");
  byId("startTitle").textContent = tr("startTitle");
  byId("startSubtitle").textContent = tr("startSubtitle");
  byId("loadCameras").textContent = tr("loadCameras");
  modelChoice.options[0].textContent = tr("forestModel");
  modelChoice.options[1].textContent = tr("imageModel");
  byId("start").textContent = tr("start");
  byId("cameraHelp").textContent = tr(cameraListLoaded ? (cameraDevice.options.length ? "cameraReady" : "cameraMissing") : "cameraPermission");
  document.querySelectorAll("[data-key]").forEach(el => el.textContent = tr(el.dataset.key));
  text.placeholder = tr("placeholder");
  showStatus(statusKey);
  notify(feedbackKey);
}
function toggleLanguage() {
  language = language === "ar" ? "en" : "ar";
  localStorage.setItem("language", language);
  clearUntil = 0;
  translate();
}
byId("language").onclick = toggleLanguage;
byId("languageMain").onclick = toggleLanguage;
byId("restart").onclick = () => stop("cameraReady");

async function post(path, body, headers = {}) {
  const response = await fetch(path, {method:"POST", headers, body, signal:AbortSignal.timeout(30000)});
  if (!response.ok) throw new Error(path);
  return response;
}
function updateText(value) {
  text.value = value.slice(0, 500);
  text.scrollTop = text.scrollHeight;
  clearUntil = 0;
  byId("clear").textContent = tr("clear");
  invalidate();
}
byId("space").onclick = () => updateText(text.value + " ");
byId("remove").onclick = () => updateText(text.value.slice(0, -1));
byId("clear").onclick = () => {
  if (!text.value) return;
  if (performance.now() < clearUntil) return updateText("");
  clearUntil = performance.now() + 5000;
  byId("clear").textContent = tr("confirm");
  setTimeout(() => {
    if (performance.now() >= clearUntil) byId("clear").textContent = tr("clear");
  }, 5050);
};

// Keep the two button columns right beside the sign box.
function placeControls() {
  if (document.querySelector("main").hidden) return;
  const box = byId("guide").getBoundingClientRect();
  const width = Math.min(170, innerWidth * 0.18), height = Math.min(130, box.height * 0.42), gap = 32;
  const left = Math.max(8, box.left - gap - width);
  const right = Math.min(innerWidth - width - 8, box.right + gap);
  const middle = box.top + box.height / 2;
  [["space", left, -1], ["remove", left, 1], ["speak", right, -1], ["clear", right, 1]].forEach(([id, x, side]) => {
    Object.assign(byId(id).style, {left: x + "px", width: width + "px", height: height + "px",
      top: middle + (side < 0 ? -height - 12 : 12) + "px"});
  });
}
window.addEventListener("resize", placeControls);

// Map camera coordinates through the same mirrored cover transform as the preview.
function project(x, y) {
  const scale = Math.max(innerWidth / canvas.width, innerHeight / canvas.height);
  return [innerWidth / 2 + (0.5 - x) * canvas.width * scale,
          innerHeight / 2 + (y - 0.5) * canvas.height * scale];
}
function releaseTarget() {
  target?.classList.remove("target");
  target = null;
  cursor.style.setProperty("--fill", "0%");
}
const mesh = byId("mesh");
const pen = mesh.getContext("2d");
const bones = [[0,1,2,3,4], [0,5,6,7,8], [5,9,10,11,12],
               [9,13,14,15,16], [13,17,18,19,20], [17,0]];
let joints = [], position, lastFrame = 0, lostAt;

function clearHand() {
  joints = [];
  position = null;
  pen.clearRect(0, 0, mesh.width, mesh.height);
  cursor.hidden = true;
  releaseTarget();
}

function resizeMesh() {
  mesh.width = innerWidth * devicePixelRatio;
  mesh.height = innerHeight * devicePixelRatio;
  pen.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  clearHand();
}
window.addEventListener("resize", resizeMesh);
resizeMesh();

// Suppress small movements at rest and follow deliberate sweeps quickly.
function smooth(previous, next, seconds, radius) {
  if (!previous) return next;
  const dx = next[0] - previous[0], dy = next[1] - previous[1];
  const distance = Math.hypot(dx, dy);
  if (distance <= radius) return previous;
  const speed = Math.min(1, (distance - radius) / (radius * 8));
  const rate = 6 + 48 * speed * speed;
  const gain = (1 - Math.exp(-rate * seconds)) * (1 - radius / distance);
  return [previous[0] + dx * gain, previous[1] + dy * gain];
}

function drawHand(points, seconds) {
  pen.clearRect(0, 0, innerWidth, innerHeight);
  if (points?.length !== 21) {
    joints = [];
    return;
  }
  joints = points.map((point, i) => smooth(joints[i], project(...point), seconds, 1.5));
  pen.beginPath();
  for (const [base, ...chain] of bones) {
    pen.moveTo(...joints[base]);
    for (const index of chain) pen.lineTo(...joints[index]);
  }
  pen.lineCap = "round";
  pen.lineJoin = "round";
  pen.strokeStyle = "#082039a8";
  pen.lineWidth = 5;
  pen.stroke();
  pen.strokeStyle = "#56f6da";
  pen.lineWidth = 2.5;
  pen.stroke();
  pen.lineWidth = 1.5;
  pen.strokeStyle = "#063a45";
  joints.forEach(([x,y], index) => {
    pen.beginPath();
    pen.arc(x, y, index === 8 ? 6 : 4, 0, Math.PI * 2);
    pen.fillStyle = index === 8 ? "#ffd36a" : "#efffff";
    pen.fill();
    pen.stroke();
  });
}

function point(result, now) {
  const seconds = Math.min(0.12, (now - lastFrame) / 1000);
  if (now - lastFrame > 350) clearHand();
  lastFrame = now;
  if (document.hidden) {
    clearHand();
    return false;
  }
  if (!result.tip || !result.extended) {
    if (lostAt === undefined) lostAt = now;
    if (now - lostAt < 120 && position) return Boolean(target);
    cursor.hidden = true;
    position = null;
    releaseTarget();
    if (now - lastSeen > 400) lockPoint = null;
    drawHand(result.landmarks, seconds);
    return false;
  }
  if (lostAt !== undefined && target) targetStart += now - lostAt;
  lostAt = undefined;
  lastSeen = now;
  drawHand(result.landmarks, seconds);
  const radius = Math.max(4, Math.min(9, innerWidth * 0.004));
  position = smooth(position, project(...result.tip), seconds, radius);
  const [x,y] = position;
  cursor.hidden = false;
  cursor.style.left = x + "px";
  cursor.style.top = y + "px";
  let button = document.elementFromPoint(x,y)?.closest("button:not(#restart)");
  // Keep a small margin around the current target so edge noise doesn't reset dwell.
  if (target && target !== button) {
    const rect = target.getBoundingClientRect();
    if (x >= rect.left - 8 && x <= rect.right + 8 &&
        y >= rect.top - 8 && y <= rect.bottom + 8) button = target;
  }
  if (lockPoint && Math.hypot(x-lockPoint.x, y-lockPoint.y) > 38 && button !== lockPoint.button)
    lockPoint = null;
  if (!button || button.disabled || lockPoint) {
    releaseTarget();
    return Boolean(button);
  }
  if (target !== button) {
    releaseTarget();
    target = button;
    targetStart = now;
    button.classList.add("target");
  }
  const progress = Math.min(1, (now - targetStart) / DWELL_MS);
  cursor.style.setProperty("--fill", progress * 100 + "%");
  if (progress === 1) {
    releaseTarget();
    lockPoint = {x,y,button};
    button.click();
  }
  return true;
}
function render(result) {
  const now = performance.now();
  const hovering = point(result, now);
  if (hovering) blockedUntil = now + 450;
  const guide = byId("guide").getBoundingClientRect();
  let centered = false;
  if (result.box) {
    const [x,y,right,bottom] = result.box;
    const [cx,cy] = project((x+right)/(2*canvas.width), (y+bottom)/(2*canvas.height));
    centered = cx > guide.left && cx < guide.right && cy > guide.top && cy < guide.bottom;
  }
  const signing = centered && now > blockedUntil && !document.hidden;
  byId("letter").textContent = signing ? result.letter : "—";
  byId("confidence").textContent = signing ? Math.round(result.confidence*100) + "%" : "";
  if (result.accepted) {
    if (signing) updateText(text.value + result.accepted);
    // The server already marked this letter as typed. Start a new session so it can be signed again.
    else session = crypto.randomUUID();
  }
  showStatus(hovering ? "hover" : text.value.length >= 500 ? "limit" :
    signing ? "signing" : "idle");
}
function resetSession() {
  session = crypto.randomUUID();
  blockedUntil = performance.now() + 450;
  releaseTarget();
}
document.addEventListener("click", event => {
  if (event.target.closest("button")) resetSession();
}, true);

async function recognize(source) {
  let started = performance.now(), count = 0;
  try {
    while (source === stream) {
      if (document.hidden) {
        await new Promise(resolve => document.addEventListener("visibilitychange", resolve, {once:true}));
        continue;
      }
      const id = session;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.88));
      if (id !== session) continue;
      const tracking = performance.now() < blockedUntil;
      const response = await post("/frame", blob, {Session:id, Model:mode, Tracking:tracking ? "only" : "both"});
      const result = await response.json();
      if (id !== session) continue;
      render(result);
      count++;
      const elapsed = performance.now() - started;
      if (elapsed >= 1000) {
        byId("fps").textContent = `${(1000 * count / elapsed).toFixed(1)} FPS`;
        started = performance.now();
        count = 0;
      }
    }
  } catch {
    if (stream === source) stop("failure");
  }
}
function stop(key) {
  stream?.getTracks().forEach(track => track.stop());
  stream = video.srcObject = null;
  session = null;
  clearHand();
  document.body.classList.remove("live");
  byId("fps").textContent = "— FPS";
  showStatus(key);
  translate();
  document.querySelector("main").hidden = true;
  byId("languageMain").hidden = true;
  byId("restart").hidden = true;
  startScreen.hidden = false;
  byId("cameraHelp").textContent = tr(key);
}
async function loadCameras() {
  const button = byId("loadCameras");
  button.disabled = true;
  byId("cameraHelp").textContent = tr("loading");
  try {
    const permissionStream = await navigator.mediaDevices.getUserMedia({video:true});
    permissionStream.getTracks().forEach(track => track.stop());
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === "videoinput");
    cameraDevice.replaceChildren(...devices.map((device, index) => {
      const option = document.createElement("option");
      option.value = device.deviceId;
      option.textContent = device.label || `Camera ${index + 1}`;
      return option;
    }));
    const savedDevice = localStorage.getItem("cameraDeviceId");
    cameraDevice.value = devices.some(device => device.deviceId === savedDevice) ? savedDevice : (devices[0]?.deviceId || "");
    cameraDevice.disabled = devices.length === 0;
    cameraListLoaded = true;
    byId("start").disabled = devices.length === 0;
    byId("cameraHelp").textContent = tr(devices.length ? "cameraReady" : "cameraMissing");
  } catch {
    byId("cameraHelp").textContent = tr("cameraPermission");
  } finally {
    button.disabled = false;
  }
}
byId("loadCameras").onclick = loadCameras;

async function startCamera() {
  byId("start").disabled = true;
  byId("cameraHelp").textContent = tr("loading");
  try {
    const previous = stream;
    previous?.getVideoTracks().forEach(track => { track.onended = null; });
    previous?.getTracks().forEach(track => track.stop());
    const selectedDevice = cameraDevice.value;
    if (!selectedDevice) throw new Error("Choose a camera first");
    const videoConstraints = {width:1280,height:720};
    if (selectedDevice) videoConstraints.deviceId = {exact:selectedDevice};
    try {
      stream = await navigator.mediaDevices.getUserMedia({video:videoConstraints});
    } catch (error) {
      if (error.name !== "OverconstrainedError") throw error;
      stream = await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:selectedDevice}}});
    }
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => stop("error");
    await video.play();
    localStorage.setItem("cameraDeviceId", selectedDevice);
    mode = modelChoice.value;
    canvas.width = 640;
    canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
    document.body.classList.add("live");
    startScreen.hidden = true;
    document.querySelector("main").hidden = false;
    byId("languageMain").hidden = false;
    byId("restart").hidden = false;
    resetSession();
    translate();
    placeControls();
    recognize(stream);
  } catch {
    stream?.getTracks().forEach(track => track.stop());
    stream = video.srcObject = null;
    byId("cameraHelp").textContent = tr("error");
  } finally {
    byId("start").disabled = !cameraDevice.value;
  }
}
byId("start").onclick = () => startCamera();
cameraDevice.onchange = () => { if (cameraDevice.value) localStorage.setItem("cameraDeviceId", cameraDevice.value); };
document.addEventListener("visibilitychange", () => {
  clearHand();
  resetSession();
});
window.addEventListener("pagehide", () => stop("loading"));
function invalidate() {
  revision++;
  audio?.pause();
  if (audio) URL.revokeObjectURL(audio.src);
  audio = null;
  window.speechSynthesis?.cancel();
  notify("");
  byId("speak").disabled = !text.value.trim();
}

async function speakText(value, button) {
  invalidate();
  const version = revision;
  const approved = value.trim();
  if (!approved) return;
  button.disabled = true;
  notify("preparing");
  try {
    const blob = await (await post("/speak", approved)).blob();
    if (version !== revision) return;
    audio = new Audio(URL.createObjectURL(blob));
    await audio.play();
    if (version === revision) notify("playing");
  } catch (error) {
    if (version !== revision) return;
    notify("failed");
    if (error.name === "NotAllowedError") {
      try {
        await post("/play", approved);
        if (version === revision) notify("playing");
        return;
      } catch { /* Try the available browser voice. */ }
    }
    if (window.speechSynthesis) {
      const utterance = new SpeechSynthesisUtterance(approved);
      utterance.lang = "en-US";
      utterance.onstart = () => { if (version === revision) notify("playing"); };
      speechSynthesis.speak(utterance);
    }
  } finally {
    if (version === revision) button.disabled = false;
  }
}
byId("speak").onclick = () => speakText(text.value, byId("speak"));
translate();

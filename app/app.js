const byId = id => document.getElementById(id);
const video = document.querySelector("video");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");
const text = byId("text");
const panel = byId("panel");
const finalText = byId("finalText");
const cursor = byId("cursor");
const feedback = byId("feedback");
let language = localStorage.getItem("language") === "en" ? "en" : "ar";
let stream, audio, session, target, targetStart, lastSeen, lockPoint;
let revision = 0, blockedUntil = 0, clearUntil = 0;
let mode = "forest", paused = false, statusKey = "loading", feedbackKey = "";
const phrases = {
  minimize: ["− تصغير", "− Minimize"], exit: ["× خروج", "× Exit"],
  closed: ["تم إيقاف الكاميرا والتطبيق. يمكنك إغلاق النافذة.", "Camera and app stopped. You can close this window."],
  minimizeHelp: ["للتصغير اضغط Windows مع السهم للأسفل", "Press Windows + Down to minimize"],
  exitFailed: ["تم إيقاف الكاميرا. لإيقاف الخادم اضغط Ctrl+C في نافذة التشغيل.", "Camera stopped. Press Ctrl+C in the terminal to stop the server."],
  space: ["مسافة", "Space"], remove: ["حذف حرف", "Delete"], clear: ["مسح الكل", "Clear all"],
  confirm: ["تأكيد المسح", "Confirm clear"], edit: ["لوحة الحروف", "Keyboard"],
  review: ["مراجعة ونطق", "Review & speak"], back: ["رجوع", "Back"],
  original: ["الأصل", "Original"], suggest: ["تصحيح", "Suggest"],
  save: ["حفظ", "Save"], speak: ["تأكيد ونطق", "Confirm & speak"],
  pause: ["إيقاف التهجئة", "Pause signing"], resume: ["متابعة التهجئة", "Resume signing"],
  start: ["تشغيل الكاميرا", "Start camera"], loading: ["جارٍ تشغيل الكاميرا…", "Starting camera…"],
  idle: ["هجّئ في الوسط أو ثبّت السبابة فوق زر", "Sign in the center or hold your index finger over a control"],
  signing: ["ثبّت الحرف في الوسط", "Hold your sign in the center"],
  hover: ["ثبّت السبابة حتى تكتمل الدائرة", "Hold your index finger until the ring fills"],
  paused: ["التهجئة متوقفة، المؤشر يعمل", "Signing paused · pointer active"],
  error: ["تحقق من إذن الكاميرا وأعد التشغيل", "Check camera access and restart"],
  failure: ["تعذّرت المعالجة، أعد تشغيل الكاميرا", "Processing failed. Restart the camera"],
  limit: ["بلغ النص 500 محرف", "500 character limit reached"],
  placeholder: ["ستظهر الحروف هنا", "Your letters appear here"],
  wait: ["جارٍ طلب اقتراح…", "Getting a suggestion…"],
  choose: ["اختر الاقتراح لاعتماده", "Select the suggestion to use it"],
  unavailable: ["الاقتراح غير متاح", "Suggestion unavailable"],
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
  byId("language").textContent = language === "ar" ? "English" : "العربية";
  byId("camera").textContent = tr(!stream ? "start" : paused ? "resume" : "pause");
  document.querySelectorAll("[data-key]").forEach(el => el.textContent = tr(el.dataset.key));
  text.placeholder = tr("placeholder");
  finalText.placeholder = tr("placeholder");
  showStatus(statusKey);
  notify(feedbackKey);
}
byId("language").onclick = () => {
  language = language === "ar" ? "en" : "ar";
  localStorage.setItem("language", language);
  translate();
};

async function post(path, body, headers = {}) {
  const response = await fetch(path, {method:"POST", headers, body, signal:AbortSignal.timeout(30000)});
  if (!response.ok) throw new Error(path);
  return response;
}
function updateText(value) {
  text.value = value.slice(0, 500);
  byId("review").disabled = !text.value.trim();
  text.scrollTop = text.scrollHeight;
  clearUntil = 0;
  byId("clear").textContent = tr("clear");
}
text.oninput = () => { byId("review").disabled = !text.value.trim(); };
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
  let button = document.elementFromPoint(x,y)?.closest("button");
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
  const duration = button.id === "exit" ? 1500 : 850;
  const progress = Math.min(1, (now - targetStart) / duration);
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
  const signing = centered && panel.hidden && !paused && now > blockedUntil && !document.hidden;
  byId("letter").textContent = signing ? result.letter : "—";
  byId("confidence").textContent = signing ? Math.round(result.confidence*100) + "%" : "";
  if (signing && result.accepted) updateText(text.value + result.accepted);
  showStatus(hovering ? "hover" : paused ? "paused" : text.value.length >= 500 ? "limit" :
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
  let start = performance.now(), count = 0;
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
      const tracking = paused || !panel.hidden || performance.now() < blockedUntil;
      const response = await post("/frame", blob, {Session:id, Model:mode, Tracking:tracking ? "only" : "both"});
      const result = await response.json();
      if (id !== session) continue;
      render(result);
      count++;
      const elapsed = performance.now() - start;
      if (elapsed >= 1000) {
        byId("fps").textContent = (1000 * count / elapsed).toFixed(1) + " FPS";
        start = performance.now();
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
}
async function startCamera() {
  byId("camera").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720}});
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => stop("error");
    await video.play();
    canvas.width = 640;
    canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
    document.body.classList.add("live");
    resetSession();
    translate();
    recognize(stream);
  } catch {
    stop("error");
  } finally {
    byId("camera").disabled = false;
  }
}
byId("camera").onclick = () => {
  if (!stream) return startCamera();
  paused = !paused;
  translate();
};
const notice = byId("notice");
byId("minimize").onclick = async () => {
  try {
    const response = await post("/minimize", "minimize");
    if ((await response.json()).minimized) return;
  } catch {
    // A native window may be unavailable when running in a browser tab.
  }
  notice.textContent = tr("minimizeHelp");
  notice.hidden = false;
  setTimeout(() => { notice.hidden = true; }, 3500);
};
byId("exit").onclick = async () => {
  invalidate();
  stop("closed");
  document.querySelectorAll("main, header, #panel").forEach(el => el.hidden = true);
  notice.hidden = false;
  notice.textContent = tr("closed");
  try {
    await post("/exit", "exit");
    window.close();
  } catch {
    notice.textContent = tr("exitFailed");
  }
};
document.addEventListener("visibilitychange", () => {
  clearHand();
  resetSession();
});
byId("model").onclick = () => {
  mode = mode === "forest" ? "image" : "forest";
  byId("model").textContent = mode === "forest" ? "Random Forest" : "MobileNetV2";
};
window.addEventListener("pagehide", () => stop("loading"));
function invalidate() {
  revision++;
  audio?.pause();
  if (audio) URL.revokeObjectURL(audio.src);
  audio = null;
  window.speechSynthesis?.cancel();
  notify("");
  byId("apply").hidden = true;
  byId("speak").disabled = !finalText.value.trim();
}
function keyboard(open) {
  byId("keys").hidden = !open;
  byId("suggest").hidden = open;
  byId("original").hidden = open;
  byId("keyboard").hidden = open;
}
function review(editing) {
  finalText.value = text.value;
  invalidate();
  keyboard(editing);
  document.querySelector("main").hidden = true;
  panel.hidden = false;
}
function closePanel() {
  invalidate();
  panel.hidden = true;
  document.querySelector("main").hidden = false;
}
byId("review").onclick = () => review(false);
byId("edit").onclick = () => review(true);
byId("keyboard").onclick = () => { invalidate(); keyboard(true); };
byId("back").onclick = closePanel;
byId("save").onclick = () => { updateText(finalText.value); closePanel(); };
finalText.oninput = invalidate;
byId("original").onclick = () => { finalText.value = text.value; invalidate(); };
for (const key of "ABCDEFGHIJKLMNOPQRSTUVWXYZ ⌫") {
  const button = document.createElement("button");
  button.textContent = key === " " ? "␣" : key;
  button.onclick = () => {
    finalText.value = key === "⌫" ? finalText.value.slice(0,-1) : (finalText.value + key).slice(0,500);
    finalText.scrollTop = finalText.scrollHeight;
    invalidate();
  };
  byId("keys").append(button);
}

byId("suggest").onclick = async () => {
  if (!finalText.value.trim()) return;
  invalidate();
  const version = revision;
  notify("wait");
  try {
    const {suggestion} = await (await post("/suggest", finalText.value)).json();
    if (version !== revision) return;
    if (!suggestion) throw new Error();
    notify("choose");
    const apply = byId("apply");
    apply.textContent = suggestion;
    apply.hidden = false;
    apply.onclick = () => { finalText.value = suggestion; invalidate(); };
  } catch {
    if (version === revision) notify("unavailable");
  }
};

byId("speak").onclick = async () => {
  invalidate();
  const version = revision;
  const approved = finalText.value.trim();
  if (!approved) return;
  updateText(approved);
  byId("speak").disabled = true;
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
    if (version === revision) byId("speak").disabled = false;
  }
};
translate();
startCamera();

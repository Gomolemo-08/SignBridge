// SignBridge — ASL Translator
// Browser-based sign language recognition using TensorFlow.js + MediaPipe HandPose

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

// Build ASL alphabet grid
const aslGrid = document.getElementById('aslGrid');
LETTERS.forEach(l => {
  const c = document.createElement('div');
  c.className = 'asl-cell';
  c.id = 'cell_' + l;
  c.textContent = l;
  aslGrid.appendChild(c);
});

// State
let detector = null;
let animFrame = null;
let currentLetter = null;
let letterWord = '';
let sentence = '';
let holdStart = null;
let lastAdded = null;
let mode = 'ASL';
let confidence = 0;
let frameCount = 0;

// DOM refs
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const ctx = overlay.getContext('2d');
const bigLetter = document.getElementById('bigLetter');
const letterName = document.getElementById('letterName');
const letterConf = document.getElementById('letterConf');
const wordDisplay = document.getElementById('wordDisplay');
const sentenceArea = document.getElementById('sentenceArea');
const confBar = document.getElementById('confBar');
const confVal = document.getElementById('confVal');
const statusPill = document.getElementById('statusPill');
const statusText = document.getElementById('statusText');
const placeholder = document.getElementById('placeholder');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingMsg = document.getElementById('loadingMsg');
const lmInfo = document.getElementById('landmarks-info');

function setStatus(s) {
  statusText.textContent = s;
  statusPill.className = 'status-pill' + (s === 'detecting' ? ' active' : '');
}

// ─── Camera + Model Init ────────────────────────────────────────────────────

async function startCamera() {
  placeholder.style.display = 'none';
  loadingOverlay.style.display = 'flex';
  loadingMsg.textContent = 'Requesting camera access...';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });
    video.srcObject = stream;
    await new Promise(r => video.onloadedmetadata = r);
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;

    loadingMsg.textContent = 'Loading HandPose model (~7MB)...';
    setStatus('loading');

    const model = handPoseDetection.SupportedModels.MediaPipeHands;
    const cfg = { runtime: 'tfjs', modelType: 'lite', maxHands: 1 };
    detector = await handPoseDetection.createDetector(model, cfg);

    loadingOverlay.style.display = 'none';
    setStatus('detecting');
    detect();
  } catch (e) {
    loadingMsg.textContent = 'Error: ' + e.message;
    setTimeout(() => {
      loadingOverlay.style.display = 'none';
      placeholder.style.display = 'flex';
    }, 3000);
  }
}

// ─── ASL Classifier ────────────────────────────────────────────────────────
// Geometric rule-based classifier using 21 hand landmark positions.
// Each landmark has (x, y, z) coordinates from MediaPipe HandPose.

function classifyASL(kp) {
  const pts = {};
  kp.forEach(k => pts[k.name] = k);

  const get = n => pts[n] || null;
  const tip = n => get(n + '_tip');
  const dip = n => get(n + '_dip');
  const mcp = n => get(n + '_mcp');
  const pip = n => get(n + '_pip');
  const wrist = get('wrist');
  if (!wrist) return null;

  function dist(a, b) {
    if (!a || !b) return 999;
    return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + ((a.z || 0) - (b.z || 0)) ** 2);
  }

  function isExtended(finger) {
    const t = tip(finger), m = mcp(finger);
    if (!t || !m) return false;
    return t.y < m.y - 15;
  }

  function isCurled(finger) {
    const t = tip(finger), p = pip(finger), m = mcp(finger);
    if (!t || !p || !m) return false;
    return t.y > p.y - 5;
  }

  function thumbExtended() {
    const tt = get('thumb_tip'), tm = get('thumb_mcp');
    if (!tt || !tm) return false;
    return dist(tt, tm) > 60;
  }

  const ext = {
    index: isExtended('index_finger'),
    middle: isExtended('middle_finger'),
    ring: isExtended('ring_finger'),
    pinky: isExtended('pinky'),
    thumb: thumbExtended()
  };

  const indexTip = tip('index_finger');
  const middleTip = tip('middle_finger');
  const thumbTip = get('thumb_tip');
  const ringTip = tip('ring_finger');
  const pinkyTip = tip('pinky');

  const fingersUp = [ext.index, ext.middle, ext.ring, ext.pinky].filter(Boolean).length;
  const indexMiddleDist = dist(indexTip, middleTip);
  const thumbIndexDist = dist(thumbTip, indexTip);
  const thumbMiddleDist = dist(thumbTip, middleTip);

  // Rule-based sign mapping
  if (!ext.index && !ext.middle && !ext.ring && !ext.pinky && !ext.thumb) return { letter: 'A', conf: 0.82 };
  if (ext.index && ext.middle && ext.ring && ext.pinky && !ext.thumb && indexMiddleDist > 30) return { letter: 'B', conf: 0.80 };
  if (!ext.index && !ext.middle && !ext.ring && !ext.pinky && thumbIndexDist < 40) return { letter: 'C', conf: 0.75 };
  if (ext.index && !ext.middle && !ext.ring && !ext.pinky && ext.thumb) return { letter: 'D', conf: 0.70 };
  if (ext.index && ext.middle && !ext.ring && !ext.pinky && indexMiddleDist < 20) return { letter: 'E', conf: 0.72 };
  if (thumbIndexDist < 30 && !ext.middle && !ext.ring && !ext.pinky) return { letter: 'F', conf: 0.70 };
  if (ext.index && !ext.middle && !ext.ring && !ext.pinky && !ext.thumb) return { letter: 'G', conf: 0.72 };
  if (!ext.index && ext.middle && !ext.ring && !ext.pinky && !ext.thumb) return { letter: 'H', conf: 0.68 };
  if (!ext.index && !ext.middle && !ext.ring && ext.pinky && !ext.thumb) return { letter: 'I', conf: 0.78 };
  if (ext.index && ext.middle && ext.ring && !ext.pinky) return { letter: 'J', conf: 0.65 };
  if (ext.index && ext.middle && ext.ring && ext.pinky && indexMiddleDist > 20) return { letter: 'K', conf: 0.65 };
  if (ext.index && !ext.middle && !ext.ring && !ext.pinky && ext.thumb && thumbIndexDist > 60) return { letter: 'L', conf: 0.82 };
  if (!ext.index && ext.middle && ext.ring && ext.pinky && ext.thumb) return { letter: 'M', conf: 0.65 };
  if (ext.index && ext.middle && ext.ring && ext.pinky && ext.thumb && indexMiddleDist < 20) return { letter: 'N', conf: 0.65 };
  if (thumbIndexDist < 40 && ext.middle && ext.ring && ext.pinky) return { letter: 'O', conf: 0.70 };
  if (fingersUp === 4 && !ext.thumb) return { letter: 'P', conf: 0.65 };
  if (!ext.index && !ext.middle && ext.ring && ext.pinky) return { letter: 'Q', conf: 0.65 };
  if (!ext.index && !ext.middle && ext.ring && ext.pinky && ext.thumb) return { letter: 'R', conf: 0.65 };
  if (ext.index && ext.middle && !ext.ring && !ext.pinky && thumbIndexDist < 35) return { letter: 'S', conf: 0.68 };
  if (ext.thumb && !ext.index && !ext.middle && !ext.ring && !ext.pinky) return { letter: 'T', conf: 0.72 };
  if (ext.index && !ext.middle && !ext.ring && ext.pinky && !ext.thumb) return { letter: 'U', conf: 0.72 };
  if (ext.index && ext.middle && !ext.ring && !ext.pinky && indexMiddleDist > 30) return { letter: 'V', conf: 0.80 };
  if (ext.index && ext.middle && ext.ring && !ext.pinky && !ext.thumb) return { letter: 'W', conf: 0.70 };
  if (!ext.index && ext.middle && ext.ring && ext.pinky && !ext.thumb) return { letter: 'X', conf: 0.65 };
  if (!ext.index && !ext.middle && !ext.ring && ext.pinky && ext.thumb) return { letter: 'Y', conf: 0.80 };
  if (ext.index && ext.middle && ext.ring && ext.pinky && !ext.thumb) return { letter: 'Z', conf: 0.65 };

  return { letter: '?', conf: 0.40 };
}

// ─── Detection Loop ─────────────────────────────────────────────────────────

async function detect() {
  if (!detector) return;
  frameCount++;

  // Process every other frame for performance
  if (frameCount % 2 === 0) {
    animFrame = requestAnimationFrame(detect);
    return;
  }

  try {
    const hands = await detector.estimateHands(video);
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (hands.length > 0) {
      const hand = hands[0];
      const kp = hand.keypoints;
      lmInfo.textContent = `LANDMARKS: ${kp.length} / 21 detected · HAND: ${hand.handedness || 'unknown'}`;
      drawSkeleton(kp);

      const result = classifyASL(kp);
      if (result && result.letter !== '?') {
        confidence = result.conf;
        confBar.style.width = Math.round(confidence * 100) + '%';
        confVal.textContent = Math.round(confidence * 100) + '%';

        if (result.letter !== currentLetter) {
          currentLetter = result.letter;
          holdStart = Date.now();
          bigLetter.textContent = result.letter;
          bigLetter.classList.add('flash');
          setTimeout(() => bigLetter.classList.remove('flash'), 200);
          letterName.textContent = 'sign: ' + result.letter;
          letterConf.textContent = Math.round(confidence * 100) + '% confidence';
          highlightCell(result.letter);
        } else if (holdStart && Date.now() - holdStart > 1400 && result.letter !== lastAdded) {
          // Held long enough — register the letter
          lastAdded = result.letter;
          letterWord += result.letter;
          updateDisplay();
          holdStart = Date.now() + 500;
        }
      } else {
        currentLetter = null;
        holdStart = null;
        letterName.textContent = 'sign not recognized';
        letterConf.textContent = '';
        confBar.style.width = '0%';
        confVal.textContent = '0%';
      }
    } else {
      lmInfo.textContent = 'LANDMARKS: 0 / 21 detected';
      currentLetter = null;
      holdStart = null;
      lastAdded = null;
      letterName.textContent = 'no hand detected';
      letterConf.textContent = '';
      confBar.style.width = '0%';
      confVal.textContent = '0%';
      document.querySelectorAll('.asl-cell').forEach(c => c.classList.remove('highlight'));
    }
  } catch (e) {
    console.error('Detection error:', e);
  }

  animFrame = requestAnimationFrame(detect);
}

// ─── Skeleton Drawing ────────────────────────────────────────────────────────

function drawSkeleton(kp) {
  const connections = [
    ['wrist', 'thumb_cmc'], ['thumb_cmc', 'thumb_mcp'], ['thumb_mcp', 'thumb_ip'], ['thumb_ip', 'thumb_tip'],
    ['wrist', 'index_finger_mcp'], ['index_finger_mcp', 'index_finger_pip'], ['index_finger_pip', 'index_finger_dip'], ['index_finger_dip', 'index_finger_tip'],
    ['wrist', 'middle_finger_mcp'], ['middle_finger_mcp', 'middle_finger_pip'], ['middle_finger_pip', 'middle_finger_dip'], ['middle_finger_dip', 'middle_finger_tip'],
    ['wrist', 'ring_finger_mcp'], ['ring_finger_mcp', 'ring_finger_pip'], ['ring_finger_pip', 'ring_finger_dip'], ['ring_finger_dip', 'ring_finger_tip'],
    ['wrist', 'pinky_mcp'], ['pinky_mcp', 'pinky_pip'], ['pinky_pip', 'pinky_dip'], ['pinky_dip', 'pinky_tip'],
    ['index_finger_mcp', 'middle_finger_mcp'], ['middle_finger_mcp', 'ring_finger_mcp'], ['ring_finger_mcp', 'pinky_mcp']
  ];

  const byName = {};
  kp.forEach(k => byName[k.name] = k);

  ctx.save();
  ctx.translate(overlay.width, 0);
  ctx.scale(-1, 1); // Mirror to match video

  // Draw bones
  connections.forEach(([a, b]) => {
    const pa = byName[a], pb = byName[b];
    if (!pa || !pb) return;
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.strokeStyle = 'rgba(30,200,130,0.6)';
    ctx.lineWidth = 2;
    ctx.stroke();
  });

  // Draw joints
  kp.forEach(k => {
    ctx.beginPath();
    ctx.arc(k.x, k.y, k.name.includes('tip') ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = k.name.includes('tip') ? '#e8401a' : '#ffffff';
    ctx.fill();
    ctx.strokeStyle = 'rgba(0,0,0,0.3)';
    ctx.lineWidth = 1;
    ctx.stroke();
  });

  ctx.restore();
}

// ─── UI Helpers ──────────────────────────────────────────────────────────────

function highlightCell(l) {
  document.querySelectorAll('.asl-cell').forEach(c => c.classList.remove('highlight'));
  const el = document.getElementById('cell_' + l);
  if (el) el.classList.add('highlight');
}

function updateDisplay() {
  wordDisplay.innerHTML = letterWord + '<span class="cursor"></span>';
}

function addSpace() {
  if (letterWord.trim()) {
    sentence += (sentence ? ' ' : '') + letterWord;
    sentenceArea.textContent = sentence;
    addToHistory(letterWord);
    letterWord = '';
    lastAdded = null;
    updateDisplay();
  }
}

function deleteLast() {
  if (letterWord.length > 0) {
    letterWord = letterWord.slice(0, -1);
    lastAdded = null;
    updateDisplay();
  } else if (sentence.length > 0) {
    const words = sentence.split(' ');
    letterWord = words.pop();
    sentence = words.join(' ');
    sentenceArea.textContent = sentence || 'Your translated sentence will appear here...';
    updateDisplay();
  }
}

function clearAll() {
  letterWord = '';
  sentence = '';
  lastAdded = null;
  updateDisplay();
  sentenceArea.textContent = 'Your translated sentence will appear here...';
  document.getElementById('histStrip').innerHTML = '';
}

function addToHistory(word) {
  const strip = document.getElementById('histStrip');
  strip.querySelectorAll('.hist-chip').forEach(c => c.classList.remove('recent'));
  const chip = document.createElement('div');
  chip.className = 'hist-chip recent';
  chip.textContent = word;
  strip.insertBefore(chip, strip.firstChild);
  if (strip.children.length > 8) strip.removeChild(strip.lastChild);
}

function setMode(m) {
  mode = m;
  document.getElementById('modeASL').className = 'mode-btn' + (m === 'ASL' ? ' active' : '');
  document.getElementById('modeNum').className = 'mode-btn' + (m === 'NUM' ? ' active' : '');
  aslGrid.innerHTML = '';
  const items = m === 'ASL' ? LETTERS : '123456789'.split('');
  items.forEach(l => {
    const c = document.createElement('div');
    c.className = 'asl-cell';
    c.id = 'cell_' + l;
    c.textContent = l;
    aslGrid.appendChild(c);
  });
}

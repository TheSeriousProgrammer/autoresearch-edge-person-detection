const $ = id => document.getElementById(id);
const models = $("models");
const preview = $("preview");
const maskCanvas = $("mask");
const base = document.createElement("canvas");
base.width = base.height = 512;
const frame = document.createElement("canvas");
let page = 1;
let nextPage = null;
let worker = null;
let requestId = 0;
let generation = 0;
let loaded = null;
let lastMask = null;
let stream = null;
let busy = false;
let selectedFiles = [];
const pending = new Map();

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function controls() {
  $("load").disabled = busy || !models.value;
  models.disabled = busy;
  $("previous").disabled = busy || page === 1;
  $("next").disabled = busy || !nextPage;
  $("images").disabled = busy || !loaded;
  $("camera").disabled = busy || !loaded || Boolean(stream);
  $("stop").disabled = !stream;
  for (const button of document.querySelectorAll(".sample, #gallery button")) {
    button.disabled = busy || !loaded;
  }
}

function stopCamera() {
  generation++;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  $("video").srcObject = null;
  controls();
}

function resetWorker(reason = "Model changed.") {
  worker?.terminate();
  worker = null;
  for (const {reject, timer} of pending.values()) {
    clearTimeout(timer);
    reject(new Error(reason));
  }
  pending.clear();
  loaded = null;
  $("experiment-link").hidden = true;
  lastMask = null;
  controls();
}

function createWorker() {
  worker = new Worker("/viewer-assets/inference-worker.mjs");
  worker.onmessage = ({data}) => {
    const request = pending.get(data.id);
    if (!request) return;
    clearTimeout(request.timer);
    pending.delete(data.id);
    if (data.error) request.reject(new Error(data.error));
    else request.resolve(data);
  };
  worker.onerror = event => {
    event.preventDefault();
    const message = "Browser runtime failed to load or crashed. Check Internet access to esm.sh/jsDelivr and browser support.";
    resetWorker(message);
    stopCamera();
    status(message, true);
  };
}

function rpc(action, args, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = ++requestId;
    const timer = setTimeout(() => {
      resetWorker("Browser inference timed out after 90 seconds. Reload the model.");
      stopCamera();
    }, 90000);
    pending.set(id, {resolve, reject, timer});
    worker.postMessage({id, action, ...args}, transfer);
  });
}

async function getJSON(url) {
  const response = await fetch(url, {redirect: "error", credentials: "omit"});
  if (!response.ok) throw new Error(`Viewer request failed (${response.status}).`);
  return response.json();
}

async function listModels(target) {
  busy = true;
  controls();
  try {
    const board = await getJSON(`/leaderboard?page=${target}&page_size=10`);
    const selection = models.value;
    const oldLabel = models.selectedOptions[0]?.textContent;
    models.replaceChildren(new Option("Choose a completed submission", ""));
    for (const group of board.groups) {
      for (const entry of group.entries) {
        models.add(new Option(
          `${entry.model_name} · ${entry.agent_name} · ${entry.submission_id.slice(0, 12)}`,
          entry.submission_id,
        ));
      }
    }
    if (selection) {
      if (!Array.from(models.options).some(option => option.value === selection)) {
        models.add(new Option(oldLabel, selection));
      }
      models.value = selection;
    }
    page = target;
    nextPage = board.next_page;
    $("page-info").textContent = `Page ${page} · ${board.total} completed`;
  } finally {
    busy = false;
    controls();
  }
}

function paint() {
  const context = preview.getContext("2d");
  context.clearRect(0, 0, 512, 512);
  context.drawImage(base, 0, 0);
  if (lastMask && $("overlay").checked) {
    context.globalAlpha = Number($("opacity").value);
    context.imageSmoothingEnabled = false;
    // Colored mask is transparent on background cells.
    context.drawImage(lastMask, 0, 0, 512, 512);
    context.globalAlpha = 1;
  }
}

function paintMask(bytes, size) {
  const overlay = document.createElement("canvas");
  overlay.width = overlay.height = size;
  const context = overlay.getContext("2d");
  const colored = context.createImageData(size, size);
  const raw = context.createImageData(size, size);
  for (let i = 0; i < bytes.length; i++) {
    colored.data.set([0, 240, 170, bytes[i] * 255], i * 4);
    raw.data.set([bytes[i] * 255, bytes[i] * 255, bytes[i] * 255, 255], i * 4);
  }
  context.putImageData(colored, 0, 0);
  maskCanvas.width = maskCanvas.height = size;
  maskCanvas.getContext("2d").putImageData(raw, 0, 0);
  lastMask = overlay;
  paint();
}

async function infer(source, width, height, label, token) {
  if (!loaded || busy || token !== generation) return;
  if (width * height > 20000000) throw new Error("Images must be at most 20 megapixels.");
  busy = true;
  controls();
  try {
    frame.width = width;
    frame.height = height;
    const ctx = frame.getContext("2d", {willReadFrequently: true});
    // Flatten transparent inputs against black, then pass RGB bytes unchanged.
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(source, 0, 0, width, height);
    const side = Math.min(width, height);
    base.getContext("2d").drawImage(
      frame, Math.floor((width - side) / 2), Math.floor((height - side) / 2),
      side, side, 0, 0, 512, 512,
    );
    lastMask = null;
    paint();
    const pixels = ctx.getImageData(0, 0, width, height);
    const result = await rpc("infer", {rgba: pixels.data.buffer, width, height}, [pixels.data.buffer]);
    if (token !== generation || !loaded) return;
    paintMask(new Uint8Array(result.mask), loaded.output_size);
    $("source-info").textContent = `${label} · ${width}×${height} → ${loaded.input_size}×${loaded.input_size} RGB → ${loaded.output_size}×${loaded.output_size} mask`;
    status(`Browser WASM model.run: ${result.inferenceMs.toFixed(2)} ms (not Pi FPS; preprocessing and output read excluded).`);
  } finally {
    busy = false;
    controls();
  }
}

async function imageSource(source, label) {
  stopCamera();
  const token = generation;
  let bitmap;
  try {
    bitmap = await createImageBitmap(source);
    await infer(bitmap, bitmap.width, bitmap.height, label, token);
  } catch (error) {
    if (token === generation) status(`Image/model could not run: ${error.message}`, true);
  } finally {
    bitmap?.close();
  }
}

  $("load").onclick = async () => {
  stopCamera();
  resetWorker();
  const token = generation;
  busy = true;
  controls();
  status("Loading browser runtime and compiling model…");
  try {
    const meta = await getJSON(`/view/models/${encodeURIComponent(models.value)}`);
    createWorker();
    await rpc("load", {url: meta.artifact_url, inputSize: meta.input_size, outputSize: meta.output_size});
    if (token !== generation) return;
    loaded = meta;
    $("experiment-link").href = `/view/submissions/${encodeURIComponent(meta.id)}`;
    $("experiment-link").hidden = false;
    $("model-info").textContent = `${meta.model_name} · ${meta.id} · ${meta.model_size_bytes.toLocaleString()} bytes`;
    maskCanvas.getContext("2d").clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    status("Model ready. Choose a sample, local images or webcam.");
  } catch (error) {
    resetWorker();
    status(`This model could not run in the browser: ${error.message}`, true);
  } finally {
    busy = false;
    controls();
  }
};
models.onchange = controls;
$("previous").onclick = () => listModels(page - 1).catch(error => status(error.message, true));
$("next").onclick = () => listModels(nextPage).catch(error => status(error.message, true));
$("opacity").oninput = paint;
$("overlay").onchange = paint;
$("stop").onclick = () => { stopCamera(); status("Webcam stopped."); };

for (const button of document.querySelectorAll(".sample")) {
  button.onclick = async () => {
    try {
      const response = await fetch(`/viewer-assets/samples/${button.dataset.image}`);
      if (!response.ok) throw new Error(`Sample unavailable (${response.status}).`);
      await imageSource(await response.blob(), button.textContent);
    } catch (error) {
      status(error.message, true);
    }
  };
}

$("images").onchange = () => {
  selectedFiles = Array.from($("images").files).slice(0, 20);
  $("gallery").replaceChildren();
  for (const file of selectedFiles) {
    const button = document.createElement("button");
    button.textContent = file.name;
    button.onclick = () => {
      if (file.size > 20 * 1024 * 1024) {
        status("Image files must be at most 20 MB.", true);
      } else {
        imageSource(file, file.name);
      }
    };
    $("gallery").append(button);
  }
  controls();
  $("gallery").firstElementChild?.click();
};

$("camera").onclick = async () => {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    status("Webcam requires HTTPS or localhost and a browser with camera support. Use local images on LAN HTTP.", true);
    return;
  }
  stopCamera();
  const token = generation;
  busy = true;
  controls();
  try {
    const candidate = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 640}, height: {ideal: 480}}, audio: false,
    });
    if (token !== generation) {
      candidate.getTracks().forEach(track => track.stop());
      return;
    }
    stream = candidate;
    $("video").srcObject = stream;
    await $("video").play();
    busy = false;
    controls();
    const loop = async () => {
      if (!stream || token !== generation) return;
      try {
        await infer($("video"), $("video").videoWidth, $("video").videoHeight, "Webcam", token);
        if (token === generation) requestAnimationFrame(loop);
      } catch (error) {
        stopCamera();
        status(`Webcam/model stopped: ${error.message}`, true);
      }
    };
    loop();
  } catch (error) {
    stopCamera();
    status(`Webcam unavailable: ${error.message}`, true);
  } finally {
    busy = false;
    controls();
  }
};

window.addEventListener("pagehide", () => { stopCamera(); resetWorker(); });

try {
  await listModels(1);
  const id = new URLSearchParams(location.search).get("submission");
  if (id) {
    const meta = await getJSON(`/view/models/${encodeURIComponent(id)}`);
    if (!Array.from(models.options).some(option => option.value === id)) {
      models.add(new Option(`${meta.model_name} · ${id.slice(0, 12)}`, id));
    }
    models.value = id;
    controls();
    $("load").click();
  }
} catch (error) {
  status(error.message, true);
}

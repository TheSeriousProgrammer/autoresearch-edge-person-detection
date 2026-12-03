// Keep the outer worker classic: LiteRT's Emscripten loader uses importScripts,
// which is forbidden in module workers. Dynamically import the public ES APIs.
let modules;

let runtime;
let model;
let inputSize;
let outputSize;
let chain = Promise.resolve();
const wasmRoot = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";

async function handle({id, action, ...args}) {
  modules ??= Promise.all([
    import("https://esm.sh/@litertjs/core@2.6.0?bundle"),
    import("./preprocess.mjs"),
  ]);
  const [{loadLiteRt, loadAndCompile, Tensor}, {prepareRGB, validateMask}] = await modules;
  if (action === "load") {
    model?.delete();
    model = null;
    // Emscripten otherwise resolves .wasm relative to this worker's local URL,
    // not the remote importScripts URL. Its supported Module hook pins assets
    // to the same version as the runtime loader.
    self.Module = {locateFile: name => new URL(name, wasmRoot).href};
    runtime ??= loadLiteRt(wasmRoot, {
      threads: false, jspi: false,
    });
    await runtime;
    const response = await fetch(args.url, {redirect: "error", credentials: "omit"});
    if (!response.ok) throw new Error(`Artifact download failed (${response.status}).`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    // Compile only the browser-local artifact, never ask the host/Pi for inference.
    const candidate = await loadAndCompile(bytes, {accelerator: "wasm"});
    try {
      const inputs = candidate.getInputDetails();
      const outputs = candidate.getOutputDetails();
      if (inputs.length !== 1 || outputs.length !== 1 ||
          Object.keys(candidate.signatures).length !== 1 ||
          inputs[0].dtype !== "uint8" || outputs[0].dtype !== "uint8" ||
          String(Array.from(inputs[0].shape)) !== `1,${args.inputSize},${args.inputSize},3` ||
          String(Array.from(outputs[0].shape)) !== `1,${args.outputSize},${args.outputSize},1`) {
        throw new Error("Artifact does not match the benchmark's uint8 tensor/signature contract.");
      }
    } catch (error) {
      candidate.delete();
      throw error;
    }
    model = candidate;
    inputSize = args.inputSize;
    outputSize = args.outputSize;
    postMessage({id, ok: true});
  } else if (action === "infer") {
    if (!model) throw new Error("Load a model first.");
    const rgb = prepareRGB(new Uint8ClampedArray(args.rgba), args.width, args.height, inputSize);
    const input = new Tensor(rgb, [1, inputSize, inputSize, 3], "uint8");
    let outputs = [];
    try {
      const start = performance.now();
      outputs = await model.run([input]);
      const inferenceMs = performance.now() - start;
      if (outputs.length !== 1) throw new Error("Expected one output tensor.");
      const data = await outputs[0].data();
      validateMask(data, outputs[0].dtype, outputs[0].shape, outputSize);
      const mask = new Uint8Array(data);
      postMessage({id, mask: mask.buffer, inferenceMs}, [mask.buffer]);
    } finally {
      for (const output of outputs) output.delete();
      input.delete();
    }
  } else {
    throw new Error("Unknown demo action.");
  }
}

// Even during a slow compile, model switches and inference never overlap.
onmessage = event => {
  chain = chain.then(() => handle(event.data)).catch(error => {
    postMessage({id: event.data.id, error: String(error.message || error)});
  });
};

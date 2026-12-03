// Pillow-style separable bilinear resampling, including antialiasing on reduction.
// Pillow quantizes normalized coefficients to 22-bit fixed point and rounds each
// pass to uint8. Canvas drawImage downsampling does not reproduce that contract.
function coefficients(source, target) {
  const scale = source / target;
  const support = Math.max(1, scale);
  return Array.from({length: target}, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(center - support + 0.5));
    const end = Math.min(source, Math.floor(center + support + 0.5));
    const weights = Array.from({length: end - first}, (_, j) =>
      Math.max(0, 1 - Math.abs((first + j + 0.5 - center) / support)));
    const sum = weights.reduce((a, b) => a + b, 0);
    return {first, weights: weights.map(w => Math.floor(w / sum * 4194304 + 0.5))};
  });
}

export function prepareRGB(rgba, width, height, size) {
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width * height > 20000000 ||
      rgba.length !== width * height * 4 ||
      !Number.isInteger(size) || size < 1 || size > 1024) {
    throw new Error("Invalid image dimensions (maximum 20 megapixels).");
  }
  const side = Math.min(width, height);
  const left = Math.floor((width - side) / 2);
  const top = Math.floor((height - side) / 2);
  const filters = coefficients(side, size);
  const round = value => Math.max(0, Math.min(255, Math.floor((value + 2097152) / 4194304)));
  const horizontal = new Uint8Array(side * size * 3);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < size; x++) {
      const {first, weights} = filters[x];
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = 0; j < weights.length; j++) {
          sum += rgba[((top + y) * width + left + first + j) * 4 + c] * weights[j];
        }
        horizontal[(y * size + x) * 3 + c] = round(sum);
      }
    }
  }
  const rgb = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const {first, weights} = filters[y];
    for (let x = 0; x < size; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = 0; j < weights.length; j++) {
          sum += horizontal[((first + j) * size + x) * 3 + c] * weights[j];
        }
        rgb[(y * size + x) * 3 + c] = round(sum);
      }
    }
  }
  return rgb;
}

export function validateMask(data, dtype, shape, size) {
  if (dtype !== "uint8" || String(Array.from(shape)) !== `1,${size},${size},1` ||
      !(data instanceof Uint8Array) || data.length !== size * size ||
      data.some(value => value !== 0 && value !== 1)) {
    throw new Error("Model output must be uint8 [1,h,w,1] with literal 0/1 values.");
  }
}

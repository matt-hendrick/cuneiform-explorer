// The browser Reader's sign decoder: from the reader ONNX graph's per-cell logits of one face to its reading, as the
// Python reader's face_read.lm_decode computes it (face_arrays.flatten_cells for a batch of one, face_arrays.
// log_softmax, decode.beam_lines with the period's sign LM and read settings, with_t=True).

import { logSoftmaxF32 } from "./f32math.ts";
import { beamLines, beamLinesNBest, framesFromDense } from "./beam.ts";
import type { BeamOptions, BeamResult, Frames, Sign } from "./beam.ts";
import { SignLM } from "./signlm.ts";

export { SignLM, beamLines, beamLinesNBest, framesFromDense, logSoftmaxF32 };
export type { BeamOptions, BeamResult, Frames, Sign };

/** The reader's class list: vocab.json (the release's, without <blank> and <unk>) behind <blank> (id 0) and <unk>
 * (cuneiform.reader.vocab.Vocab). */
export function buildItos(vocabJson: readonly string[]): string[] {
  if (vocabJson.includes("<blank>") || vocabJson.includes("<unk>")) throw new Error("vocab.json holds <blank>/<unk>");
  if (!vocabJson.includes("<nl>")) throw new Error("vocab.json has no <nl>: not a face reader vocabulary");
  return ["<blank>", "<unk>", ...vocabJson];
}

/** A period's decode settings from its release manifest (manifest-<period>.json "read.env": LM_ALPHA, LM_BETA,
 * LM_BLANK). A missing one stops (the Python reader has no default for them either). */
export function settingsFromManifest(manifest: { read?: { env?: Record<string, string> } }): BeamOptions {
  const env = manifest.read?.env ?? {};
  const num = (k: string): number => {
    const v = env[k];
    if (v === undefined || v === "" || !Number.isFinite(Number(v))) throw new Error(`manifest read.env.${k} missing`);
    return Number(v);
  };
  return { alpha: num("LM_ALPHA"), beta: num("LM_BETA"), blankPenalty: num("LM_BLANK") };
}

/** Load a shipped sign LM (.pkl bytes, as in the release). */
export function loadSignLM(bytes: ArrayBuffer | Uint8Array): SignLM {
  return SignLM.fromPickle(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
}

export interface FaceReading {
  lines: string[][];                // signs per line, in reading order
  confidence: number[][];           // per sign: the witness frame's posterior (decode.beam_lines' confidence)
  cell: (number | null)[][];        // per sign: its frame t, the cell (row t / gridWidth, column t % gridWidth)
  gridWidth: number;                // W/4
  score: number;                    // the best entry's final beam score (float32)
}

/** Decode one face: LOGITS the raw per-cell logits (the ONNX output "cells", float32, C order), DIMS [1, H/16, W/4, V],
 * ITOS buildItos(vocab.json), LM the period's SignLM (null: no LM, as the reader never runs it), OPTIONS the period's
 * settings (settingsFromManifest). */
export function decodeFace(logits: Float32Array, dims: readonly number[], itos: readonly string[], lm: SignLM | null,
                           options: BeamOptions): FaceReading {
  if (dims.length !== 4 || dims[0] !== 1) throw new Error(`decodeFace: dims ${JSON.stringify(dims)}, not [1, H, W, V]`);
  const [, h, w, V] = dims;
  if (V !== itos.length) throw new Error(`decodeFace: ${V} classes but itos holds ${itos.length}`);
  if (itos[0] !== "<blank>") throw new Error("decodeFace: itos[0] must be <blank>");
  const T = h * w;
  if (logits.length !== T * V) throw new Error(`decodeFace: ${logits.length} logits for dims ${JSON.stringify(dims)}`);
  const lp = logSoftmaxF32(logits, T, V);
  const r = beamLines(framesFromDense(lp, T, V, options.prune ?? -8.0), itos, lm, options);
  return {
    lines: r.lines.map((ln) => ln.map((s) => s.sign)),
    confidence: r.lines.map((ln) => ln.map((s) => s.conf)),
    cell: r.lines.map((ln) => ln.map((s) => s.t)),
    gridWidth: w,
    score: r.score,
  };
}

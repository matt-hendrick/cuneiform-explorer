export const milestones = [
  [
    "L-0022",
    "First trials",
    "From prompts to OCR",
    "In the original trial on 20 Ur III tablets, Claude scored 20.2% sign F1 and still scored 15.9% against the wrong tablet. A trained reader using Claude’s line counts reached 30.9%.",
  ],
  [
    "L-0037",
    "Line breaks",
    "Read the whole face",
    "Training on whole faces unlocked five times as much text. Without a language model, the line reader scored 40.7% sign F1 and the whole-face reader 62.1% on 149 Ur III tablets.",
  ],
  [
    "L-0046",
    "Image scale",
    "Measure sign height",
    "On 75 Old Babylonian letters, sizing the image by detected signs raised sign F1 from 35.6% to 51.3%. Using the known line count gave 49.4%.",
  ],
  [
    "F-0206",
    "Five periods",
    "Train one shared reader",
    "On validation tablets, the shared reader improved sign F1 by 6.4 points on Old Babylonian and 3.7 points on Ur III. Fine-tuning it for each period gave no consistent advantage.",
  ],
  [
    "F-0634",
    "Ten periods",
    "Test what transfers",
    "In two short trials, training on ten periods instead of five recovered 501 and 522 more exact lines on the added periods. The early gain on the original five did not hold up.",
  ],
  [
    "F-1179",
    "Word readings",
    "Retrain the word model",
    "On the same 245 Ur III readings, word F1 rose from 61.8% to 76.6% by matching the old word model’s sign labels to the new reader’s. Retraining the word model brought it to 79.8%.",
  ],
] as const;

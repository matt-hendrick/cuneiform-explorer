export const milestones = [
  {
    id: "L-0022", name: "Line recognition", score: "20.2 → 30.9%", metric: "Sign F1 · Ur III",
    title: "A trained reader overtook Claude",
    evidence: "Claude scored 20.2% on 20 tablets. The same readings scored 15.9% against other tablets’ texts. A model trained to read lines reached 30.9% using Claude’s line counts.",
  },
  {
    id: "L-0037", name: "Whole faces", score: "40.7 → 62.1%", metric: "Sign F1 · Ur III",
    title: "The reader learned where lines break",
    evidence: "Training on whole tablet faces made five times as much text usable. On 149 tablets, the new reader beat the model trained on individual lines. Both used estimated line counts.",
  },
  {
    id: "L-0046", name: "Image scale", score: "35.6 → 51.3%", metric: "Sign F1 · Old Babylonian",
    title: "Sign height set the scale",
    evidence: "Photos show tablets at different magnifications. On 75 letters, resizing each photo using the height of detected signs worked better than estimating scale from the whole image.",
  },
  {
    id: "F-0206", name: "Shared training", score: "66.3 → 72.2%", metric: "Sign F1 · Old Babylonian",
    title: "One reader beat five specialists",
    evidence: "A single model trained across five periods beat each period’s specialist on the same photographs. On 75 Old Babylonian letters, sign F1 rose by 5.9 percentage points.",
  },
  {
    id: "F-1179", name: "Word readings", score: "61.8 → 79.8%", metric: "Word F1 · Ur III",
    title: "Most of the gain came from matching sign labels",
    evidence: "On 245 tablets, translating the new reader’s sign labels into the old word model’s vocabulary raised word F1 to 76.6%. Retraining brought it to 79.8%. The predicted signs stayed the same.",
  },
  {
    id: "F-1330", name: "Reader 1.0", score: "+1,488 lines", metric: "Exact lines · ten periods",
    title: "Training expanded to ten periods",
    evidence: "Reader 1.0 recovered 5,520 of 20,152 benchmark lines exactly, up from 4,032 for the five-period reader. The earlier model had trained on some benchmark tablets.",
  },
] as const;

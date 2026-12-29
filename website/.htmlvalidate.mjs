// HTML validation of the built site (`npm run check:html`, after `npm run build`).
export default {
  extends: ["html-validate:recommended"],
  rules: {
    // Titles name a tablet or a withheld reason in full; a search-snippet length is not a validity check.
    "long-title": "off",
    // Scroll containers keep an explicit role="region" that styles and browser tests select by; a labelled <section>
    // would expose the same landmark.
    "prefer-native-element": ["error", { exclude: ["region"] }],
  },
};

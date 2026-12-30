import { gunzipSync } from "node:zlib";

// Compact stages store page HTML as gzip. Older stages and patches may be plain.
// Call only for page HTML, never for downloads or compressed search assets.
export const isGzip = bytes => bytes[0] === 0x1f && bytes[1] === 0x8b;
export const decodeHtml = bytes => isGzip(bytes) ? gunzipSync(bytes) : bytes;

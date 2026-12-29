import { checksBytes, photoCheck, type PhotoRecord } from "../lib/photo-check";

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function loadPhoto(url: string, rec: PhotoRecord) {
  const img = new Image();
  img.alt = "Photo of the tablet";
  let sha: string | null = null;
  let local: string | undefined;
  try {
    if (checksBytes(rec)) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      sha = await sha256Hex(buf);
      img.src = local = URL.createObjectURL(new Blob([buf]));
    } else {
      img.src = url;
    }
    await img.decode();
    const natural: [number, number] = [img.naturalWidth, img.naturalHeight];
    return { img, natural, check: photoCheck(rec, natural, sha) };
  } finally {
    if (local) URL.revokeObjectURL(local);
  }
}

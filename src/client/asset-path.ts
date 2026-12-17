// A tab keeps its original build for every lazy read, including subsequent searches.
export function assetPath(path: string): string {
  const prefix = document.documentElement.dataset.assets;
  if (prefix === undefined) throw new Error("Missing asset path. Reload the page.");
  return prefix + path;
}

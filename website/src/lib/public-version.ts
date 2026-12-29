export function readerName(id: string): string {
  return id.replace(/^Cuneiform Reader-(?=\d)/, "Cuneiform Reader ");
}

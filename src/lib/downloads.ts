// The release files the site serves for download, as they are in the release folder.
import { TABLE_FILES } from "./release/types";

export const DOWNLOADS = ["release.json", "schema.json", ...TABLE_FILES] as const;

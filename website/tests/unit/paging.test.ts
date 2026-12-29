import { describe, expect, test } from "vitest";
import { LIST_PAGE, listPages, pageHref } from "../../src/lib/paging";
import type { TabletRow } from "../../src/lib/release/types";

describe("listPages", () => {
  test("cuts a list in P-number order into pages, the first at the list's own address", () => {
    const rows = Array.from({ length: LIST_PAGE + 1 }, (_, i) => ({ id: `P${LIST_PAGE + 1 - i}` }) as TabletRow);
    const pages = listPages(rows, "/periods/ur3/");
    expect(pages.map((p) => [p.page, p.list.rows.length, p.list.pages])).toEqual([[undefined, LIST_PAGE, 2], ["2", 1, 2]]);
    expect(pages[0]!.list.rows[0]!.id).toBe("P1");
    expect(pages[1]!.list.rows[0]!.id).toBe(`P${LIST_PAGE + 1}`);
    expect([pageHref("/periods/ur3/", 0), pageHref("/periods/ur3/", 1)]).toEqual(["/periods/ur3/", "/periods/ur3/2/"]);
  });
});

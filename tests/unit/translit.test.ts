import { describe, expect, it } from "vitest";
import { reading, readingParts, signName } from "../../src/lib/translit";
import { normaliseReading, normaliseSign } from "../../src/lib/search/query";

describe("transliteration display", () => {
  it("converts letters and subscripts value indices", () => {
    expect(reading("kiszib3")).toBe("kišib₃");
    expect(reading("sze3")).toBe("še₃");
    expect(reading("{d}szu-{d}suen")).toBe("{d}šu-{d}suen");
    expect(reading("i3-gal2")).toBe("i₃-gal₂");
    expect(reading("dux")).toBe("duₓ");
    expect(reading("s,e-t,u-ha-jar")).toBe("ṣe-ṭu-ḫa-ĝar");
  });
  it("keeps counts and sign names in capitals as they are", () => {
    expect(reading("3(disz)")).toBe("3(diš)");
    expect(reading("1/2(disz)")).toBe("1/2(diš)");
    expect(reading("1(gesz2)")).toBe("1(geš₂)");
    expect(reading("|SAL.TUG2|")).toBe("|SAL.TUG2|");
    expect(signName("USZ")).toBe("UŠ");
    expect(signName("|HI×BAD|")).toBe("|ḪI×BAD|");
  });
  it("keeps a copied J sign separate from the existing Ĝ alias for G", () => {
    expect(normaliseSign(signName("JIR2@G"))).toBe("JIR2@G");
    expect(normaliseSign("ĜIR2@G")).toBe("GIR2@G");
    expect(reading("jir2")).toBe("ĝir₂");
  });
  it("cuts out determinatives for superscript", () => {
    expect(readingParts("{d}szul-gi")).toEqual([{ text: "d", determinative: true }, { text: "šul-gi", determinative: false }]);
  });
  it("search folds the displayed form back to the data's", () => {
    expect(normaliseReading(reading("kiszib3"))).toBe("kiszib3");
    expect(normaliseReading("ᵈšu-ᵈsuen")).toBe("{d}szu-{d}suen");
    expect(normaliseReading(reading("s,e-t,u"))).toBe("s,e-t,u");
    expect(normaliseSign(signName("USZ"))).toBe("USZ");
  });
});

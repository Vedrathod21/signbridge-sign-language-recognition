/** Gloss buffer -> display text. Refuses unvalidated entries in strict mode. */
import fs from "node:fs";

export interface LexiconEntry {
  text: string;
  validated: boolean;
  validator: string | null;
  region: string | null;
}

export class Lexicon {
  entries: Record<string, LexiconEntry>;

  constructor(entries: Record<string, Partial<LexiconEntry> & { text: string }>) {
    this.entries = {};
    for (const [k, v] of Object.entries(entries)) {
      this.entries[k] = {
        text: v.text,
        validated: Boolean(v.validated),
        validator: v.validator ?? null,
        region: v.region ?? null,
      };
    }
  }

  static fromJson(filePath: string): Lexicon {
    const raw = fs.readFileSync(filePath, "utf-8");
    return new Lexicon(JSON.parse(raw));
  }
}

export class GlossBuffer {
  lex: Lexicon;
  strict: boolean;
  maxLen: number;
  glosses: string[] = [];
  skipped: string[] = [];

  constructor(lexicon: Lexicon, strict = true, maxLen = 12) {
    this.lex = lexicon;
    this.strict = strict;
    this.maxLen = maxLen;
  }

  add(gloss: string): boolean {
    const e = this.lex.entries[gloss];
    if (!e || (this.strict && !(e.validated && e.validator))) {
      this.skipped.push(gloss);
      return false;
    }
    this.glosses.push(gloss);
    if (this.glosses.length > this.maxLen) {
      this.glosses = this.glosses.slice(-this.maxLen);
    }
    return true;
  }

  text(): string {
    return this.glosses
      .map((g) => {
        const e = this.lex.entries[g];
        return e.validated ? e.text : `${e.text}*`;
      })
      .join(" ");
  }

  clear(): void {
    this.glosses = [];
    this.skipped = [];
  }
}

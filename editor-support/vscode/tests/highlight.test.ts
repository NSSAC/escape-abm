// Highlighting tests for the VS Code extension.
// Run: pnpm test

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { test } from "node:test";
import oniguruma from "vscode-oniguruma";
import vsctm from "vscode-textmate";

// The TextMate scope of each class.
const SCOPES: Record<string, string> = {
  none: "",
  comment: "comment.line",
  string: "string.quoted",
  template: "meta.preprocessor",
  number: "constant.numeric",
  keyword: "keyword.control",
  annotation: "storage.modifier",
  type: "entity.name.type",
  constant: "constant.language",
  function: "entity.name.function",
  builtin: "support.function",
  field: "variable.other.property",
  operator: "keyword.operator",
};

// Scopes that no color theme is expected to style.
const PLAIN_SCOPES = new Set(["source.esl", "meta.enum.esl"]);

const ROOT = path.resolve(import.meta.dirname, "..");
const SUPPORT = path.resolve(ROOT, "..");

function read(...parts: string[]): string {
  return readFileSync(path.resolve(...parts), "utf8");
}

async function loadGrammar(): Promise<vsctm.IGrammar> {
  const manifest = JSON.parse(read(ROOT, "package.json"));
  const { scopeName, path: grammarPath } = manifest.contributes.grammars[0];

  const wasm = createRequire(import.meta.url).resolve(
    "vscode-oniguruma/release/onig.wasm",
  );
  await oniguruma.loadWASM(readFileSync(wasm));

  const registry = new vsctm.Registry({
    onigLib: Promise.resolve({
      createOnigScanner: (sources) => new oniguruma.OnigScanner(sources),
      createOnigString: (text) => new oniguruma.OnigString(text),
    }),
    loadGrammar: async (name) =>
      name === scopeName
        ? vsctm.parseRawGrammar(read(ROOT, grammarPath), grammarPath)
        : null,
  });
  const grammar = await registry.loadGrammar(scopeName);
  assert.ok(grammar);
  return grammar;
}

function tokenize(grammar: vsctm.IGrammar, lines: string[]): vsctm.IToken[][] {
  let state = vsctm.INITIAL;
  return lines.map((line) => {
    const result = grammar.tokenizeLine(line, state);
    state = result.ruleStack;
    return result.tokens;
  });
}

// Return the innermost scope that a theme can style, or "".
function scopeAt(tokens: vsctm.IToken[], column: number): string {
  const token = tokens.find(
    (t) => t.startIndex <= column && column < t.endIndex,
  );
  assert.ok(token, `No token at column ${column}`);
  return token.scopes.findLast((s) => !PLAIN_SCOPES.has(s)) ?? "";
}

function matches(className: string, scope: string): boolean {
  const want = SCOPES[className];
  assert.notEqual(want, undefined, `Unknown class ${className}`);
  if (className === "none") {
    return scope === "";
  }
  return (
    scope.startsWith(want) ||
    (className === "constant" && scope.startsWith("variable.other.constant"))
  );
}

const grammar = await loadGrammar();

test("the fixture has the expected scopes", () => {
  const lines = read(SUPPORT, "tests/highlight.esl").split("\n");
  const tokens = tokenize(grammar, lines);
  const failures: string[] = [];
  let count = 0;
  let codeRow = -1;

  lines.forEach((line, row) => {
    const caret = /^#(\s+)\^ ([a-z]+)$/.exec(line);
    const arrow = /^# <- ([a-z]+)$/.exec(line);
    if (!caret && !arrow) {
      codeRow = row;
      return;
    }
    const column = caret ? caret[1].length + 1 : 0;
    const className = caret ? caret[2] : arrow![1];
    const scope = scopeAt(tokens[codeRow], column);
    count += 1;
    if (!matches(className, scope)) {
      failures.push(
        `line ${row + 1}: expected ${className}, got "${scope}"`,
      );
    }
  });

  assert.ok(count > 0);
  assert.deepEqual(failures, []);
});

test("the example has highlighting and leaves no construct open", () => {
  const lines = read(SUPPORT, "../examples/example1.esl").split("\n");
  const tokens = tokenize(grammar, [...lines, "x"]);
  assert.ok(
    tokens.flat().some((t) => t.scopes.includes("keyword.control.esl")),
  );
  assert.deepEqual(tokens.at(-1)![0].scopes, ["source.esl"]);
});

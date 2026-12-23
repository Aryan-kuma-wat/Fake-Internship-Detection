// Reads a JSON list of texts on stdin and prints the browser engine's results.
import { readFileSync } from "node:fs";
import { analyse, buildModel, buildRules } from "../web/engine.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const model = buildModel(read("../web/model.json"));
const rules = buildRules(read("../web/rules.json"));
const texts = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(texts.map((t) => analyse(t, model, rules))));

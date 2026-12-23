import { analyse, buildModel, buildRules } from "./engine.js";

const EXAMPLES = {
  fee: `Work from home internship for college students. No experience required.

Pay Rs. 999 registration fee to get started and earn Rs. 50,000 per month guaranteed. Send your Aadhaar card photo to confirm your seat.

WhatsApp us now, limited slots!`,
  polite: `Software Engineering Intern at NextStep Solutions Pvt. Ltd., Bangalore.

Selected interns will join our product team and work with a senior mentor for three months. Requirements: basic Python and good communication skills.

To receive your offer letter, please complete a refundable onboarding payment of Rs. 2,499 and share your bank details with our HR team.`,
  cheque: `Payroll assistant, part time, fully remote.

You will receive cheques from our clients, deposit them in your own account and forward the balance to our vendors. Keep 10 percent of every transfer as your commission.`,
  ordinary: `Marketing Intern, six months, hybrid in Pune.

You will plan our social media calendar, write two blog posts a month and report on campaign results each Friday. You will work with our content lead and the design team, and present your findings to the marketing manager at the end of each month.

We are looking for a student or recent graduate with clear written English and some experience with Canva or Figma. The stipend is Rs. 12,000 per month. We never charge applicants any fee. The process is a short writing task followed by two interviews.`,
};

const VERDICTS = {
  high: ["Strong warning signs", "Don't pay, and don't send documents. Check the company through a source you find yourself."],
  caution: ["Some warning signs", "This could still be genuine. Check the points below before you reply."],
  low: ["No strong warning signs found", "That is not a clean bill of health: this checker misses many fakes. Verify the company before sharing personal details."],
  unknown: ["Not enough text to judge", "Paste the full posting, including the role, the requirements and how to apply."],
};

const $ = (id) => document.getElementById(id);
const input = $("posting");
let engine = null;
let metrics = null;

const escapeHtml = (s) =>
  s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const getJson = async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
};

async function load() {
  try {
    const [model, rules, report] = await Promise.all([
      getJson("web/model.json"),
      getJson("web/rules.json"),
      getJson("reports/metrics.json"),
    ]);
    engine = { model: buildModel(model), rules: buildRules(rules) };
    metrics = report;
    $("check").disabled = false;
    $("status").textContent = "";
    showMetrics();
  } catch {
    $("status").textContent = "The checker didn't load. Check your connection and reload the page.";
  }
}

// Mark the sentences that triggered a rule, keeping the original text intact.
function markUp(text, flags) {
  const spans = [];
  flags.forEach((flag, i) => {
    const start = text.replaceAll("\u2019", "'").replaceAll("\u00a0", " ").indexOf(flag.evidence);
    if (start < 0) return;
    const existing = spans.find((s) => s.start === start);
    if (existing) existing.notes.push(i + 1);
    else spans.push({ start, end: start + flag.evidence.length, notes: [i + 1], severity: flag.severity });
    if (existing && flag.severity === "critical") existing.severity = "critical";
  });
  spans.sort((a, b) => a.start - b.start);
  let html = "";
  let position = 0;
  for (const s of spans) {
    if (s.start < position) continue;
    html += escapeHtml(text.slice(position, s.start));
    html += `<mark class="${s.severity}">${escapeHtml(text.slice(s.start, s.end))}<sup>${s.notes.join(", ")}</sup></mark>`;
    position = s.end;
  }
  return html + escapeHtml(text.slice(position));
}

function modelNote({ band }) {
  const { high, caution_or_high: caution } = metrics.test;
  const flagged = (c) => c.true_positives + c.false_positives;
  if (band === "high")
    return `The wording is close to known fakes. In testing, ${high.true_positives} of ${flagged(high)} postings scored this high were fake.`;
  if (band === "caution") {
    const fakes = caution.true_positives - high.true_positives;
    const total = flagged(caution) - flagged(high);
    return `The wording has something in common with known fakes. In testing, ${fakes} of ${total} postings scored in this range were fake.`;
  }
  if (band === "low")
    return `The wording looks like ordinary postings. In testing, the model missed ${caution.false_negatives} of ${metrics.data.test_fakes} fakes this way.`;
  return "The text is too short for the model, so only the written rules were applied.";
}

function render(text, result) {
  const [title, advice] = VERDICTS[result.verdict];
  $("sheet").innerHTML = markUp(text, result.flags);
  $("verdict").textContent = title;
  $("advice").textContent = advice;
  $("result").dataset.verdict = result.verdict;
  $("flags").innerHTML = result.flags
    .map((f) => `<li class="${f.severity}"><strong>${escapeHtml(f.label)}</strong><span>${escapeHtml(f.advice)}</span></li>`)
    .join("");
  $("model-note").textContent = modelNote(result.model);
  const showTerms = ["high", "caution"].includes(result.model.band) && result.model.top_terms.length;
  $("terms").hidden = !showTerms;
  const readable = { xxmoney: "an amount of money", xxurl: "a link", xxemail: "an email address", xxphone: "a phone number" };
  $("term-list").textContent = result.model.top_terms
    .map((t) => t.split(" ").map((w) => readable[w] || w).join(" "))
    .join(", ");
  $("editor").hidden = true;
  $("result").hidden = false;
  $("result").focus({ preventScroll: true });
  $("checker").scrollIntoView({ block: "start" });
}

function check() {
  const text = input.value.trim();
  if (!text) {
    $("status").textContent = "Paste a posting first, or open one of the examples.";
    input.focus();
    return;
  }
  $("status").textContent = "";
  render(text, analyse(text, engine.model, engine.rules));
}

function showMetrics() {
  const { data, test, leaky_random_split_for_comparison: leaky } = metrics;
  const percent = (x) => `${Math.round(x * 100)}%`;
  const n = (x) => x.toLocaleString("en-IN");
  const values = {
    testRows: n(data.test_rows),
    testFakes: n(data.test_fakes),
    trainRows: n(data.train_rows),
    highPrecision: percent(test.high.precision),
    highRecall: percent(test.high.recall),
    cautionPrecision: percent(test.caution_or_high.precision),
    cautionRecall: percent(test.caution_or_high.recall),
    ap: test.average_precision.toFixed(2),
    baseline: test.baseline_average_precision.toFixed(2),
    leakyAp: leaky.average_precision.toFixed(2),
    allLegit: percent(test.baseline_accuracy_all_legit),
  };
  document.querySelectorAll("[data-metric]").forEach((el) => {
    el.textContent = values[el.dataset.metric];
  });
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (engine) check();
});
$("edit").addEventListener("click", () => {
  $("result").hidden = true;
  $("editor").hidden = false;
  input.focus();
});
document.querySelectorAll("[data-example]").forEach((button) =>
  button.addEventListener("click", () => {
    if (!engine) return;
    input.value = EXAMPLES[button.dataset.example];
    check();
  })
);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && engine) check();
});

load();

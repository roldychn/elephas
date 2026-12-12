const $ = selector => document.querySelector(selector);
const selectors = ["#time", "#copies"];
const labels = document.querySelectorAll("[data-zh]");
const english = Array.from(labels, node => node.innerHTML);
const params = new URLSearchParams(location.search);
let zh = params.get("lang") === "zh";
const preset = params.get("case");
if (/^[1-9]$/.test(preset)) {
  const index = Number(preset) - 1;
  selectors.forEach((id, group) => {
    const selected = group ? index % 3 : Math.floor(index / 3);
    $(id).querySelectorAll("button").forEach((button, i) =>
      button.setAttribute("aria-pressed", String(i === selected)));
  });
}
const t = (en, cn) => zh ? cn : en;
function render() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  labels.forEach((node, i) => { node.innerHTML = zh ? node.dataset.zh : english[i]; });
  $("#lang").textContent = zh ? "English" : "简体中文";
  $("#lang").lang = zh ? "en" : "zh-CN";
  const [time, copies] = selectors.map(id =>
    [...$(id).querySelectorAll("button")].findIndex(b => b.ariaPressed === "true")
  );
  const index = time * 3 + copies;
  const run = runs[index];
  if (location.protocol === "https:" || location.protocol === "http:") {
    const query = new URLSearchParams({ lang: zh ? "zh" : "en", case: String(index + 1) });
    history.replaceState(null, "", "?" + query);
  }
  const audit = run.audit;
  const current = title => run.history.find(row => row.title === title && row.status === "current").quote;
  $("#when").textContent = current("Backup window").match(/\d+:\d+/)[0];
  $("#count").textContent = current("Retention").match(/\d+/)[0];
  const timeStale = audit.regressed_to_superseded.length > 0;
  const missing = title => audit.missing_constraints.some(m => m.title === title);
  const matches = t("Matches the saved rule", "与原话一致");
  const absent = t("Missing from summary", "摘要中缺失");
  $("#summary").textContent = run.summary;
  $("#timeStatus").textContent = timeStale ? t("Old time caught", "发现旧时间") : missing("Backup window") ? absent : matches;
  $("#copyStatus").textContent = missing("Retention") ? (run.copies ? t("Count needs review", "份数需要核对") : absent) : matches;
  $("#timeStatus").classList.toggle("warn", timeStale || missing("Backup window"));
  $("#copyStatus").classList.toggle("warn", missing("Retention"));
  $("#cost").textContent = run.estimated_tokens + " / " + run.budget + t(" est. tokens", " token（估算）");
  $("meter").value = run.estimated_tokens;
  $("#history").textContent = run.history.map(row => row.source + "  " + row.status + "  " + row.quote).join("\n");
  $("#brief").textContent = run.brief;
  $("#command").textContent = 'uvx elephas-mcp rescue --summary "' + run.summary + '"';
}
selectors.forEach(id => $(id).querySelectorAll("button").forEach(button => {
  button.onclick = () => {
    $(id).querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    render();
  };
}));
$("#lang").onclick = () => { zh = !zh; render(); };
$("#copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("#command").textContent);
    $("#copy").textContent = t("Copied", "已复制");
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("#command"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    $("#copy").textContent = t("Selected", "已选中");
  }
};
render();

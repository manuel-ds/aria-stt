// The page's two languages. Static text lives in the HTML twice ([data-l="it"] and [data-l="en"]),
// one of the two hidden by CSS; text made by the scripts goes through t(italian, english).
// Aria-STT always listens to Italian: only the page's own words change.
const KEY = "aria-stt-lang";
const listeners = [];

function initial() {
  const asked = new URLSearchParams(location.search).get("lang");
  if (asked === "it" || asked === "en") return asked;
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "it" || saved === "en") return saved;
  } catch {}
  return (navigator.language || "it").toLowerCase().startsWith("it") ? "it" : "en";
}

export let lang = initial();
document.documentElement.lang = lang;
document.documentElement.dataset.lang = lang;

export function t(it, en) {
  return lang === "en" ? en : it;
}

export function setLang(next) {
  lang = next;
  document.documentElement.lang = next;
  document.documentElement.dataset.lang = next;
  try {
    localStorage.setItem(KEY, next);
  } catch {}
  for (const el of document.querySelectorAll("[data-it-attr]")) applyAttrs(el);
  listeners.forEach((f) => f(next));
}

export function onLang(f) {
  listeners.push(f);
}

// attributes in two languages: data-it-attr='{"aria-label": "…"}' and data-en-attr='{"aria-label": "…"}'
function applyAttrs(el) {
  const attrs = JSON.parse((lang === "en" ? el.dataset.enAttr : el.dataset.itAttr) || "{}");
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
}
for (const el of document.querySelectorAll("[data-it-attr]")) applyAttrs(el);

// numbers: "8,3" and "1.143" in Italian, "8.3" and "1,143" in English
export function num(x, decimals = 0) {
  return x.toLocaleString(lang === "en" ? "en-US" : "it-IT", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

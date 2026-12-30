// Render arithmatex output (\( \) inline, \[ \] display) with the bundled KaTeX.
// Shared macros fix the notation of the Math > Notation page.
const TR_KATEX_MACROS = {
  "\\E": "\\mathbb{E}",
  "\\Var": "\\operatorname{Var}",
  "\\Cov": "\\operatorname{Cov}",
  "\\Prob": "\\mathbb{P}",
  "\\R": "\\mathbb{R}",
  "\\N": "\\mathcal{N}",
  "\\1": "\\mathbb{1}",
  "\\yhat": "\\hat{y}",
  "\\given": "\\,\\vert\\,",
  "\\argmin": "\\operatorname*{arg\\,min}",
  "\\argmax": "\\operatorname*{arg\\,max}",
  "\\diag": "\\operatorname{diag}",
  "\\tr": "\\operatorname{tr}",
  "\\CRPS": "\\operatorname{CRPS}",
  "\\NLL": "\\operatorname{NLL}",
};

document$.subscribe(({ body }) => {
  renderMathInElement(body, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
    ],
    ignoredClasses: ["highlight", "md-code"],
    macros: TR_KATEX_MACROS,
    trust: (ctx) => ctx.command === "\\htmlId",
    strict: "ignore",
    throwOnError: false,
  });
});

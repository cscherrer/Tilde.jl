(function () {
  function isDarkTheme() {
    var cls = document.documentElement.className || "";
    return (
      cls.indexOf("dark") !== -1 ||
      cls.indexOf("frappe") !== -1 ||
      cls.indexOf("macchiato") !== -1 ||
      cls.indexOf("mocha") !== -1
    );
  }

  async function initMermaid() {
    var codeBlocks = document.querySelectorAll("pre > code.language-mermaid");
    if (!codeBlocks.length) return;

    var mod;
    try {
      mod = await import(
        "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs"
      );
    } catch (err) {
      console.warn("Mermaid ESM unavailable; keeping raw code blocks.", err);
      return;
    }
    var mermaid = mod.default;

    var containers = [];
    codeBlocks.forEach(function (code) {
      var pre = code.parentElement;
      var wrapper = document.createElement("div");
      wrapper.className = "mermaid-diagram";
      wrapper.style.textAlign = "center";
      wrapper.style.margin = "1.5rem 0";
      wrapper.style.overflowX = "auto";
      wrapper.dataset.mermaidSrc = code.textContent.trim();
      pre.parentNode.replaceChild(wrapper, pre);
      containers.push(wrapper);
    });

    var renderSeq = 0;
    async function renderAll() {
      var seq = ++renderSeq;
      mermaid.initialize({
        startOnLoad: false,
        theme: isDarkTheme() ? "dark" : "default",
        securityLevel: "strict",
      });
      for (var i = 0; i < containers.length; i++) {
        var el = containers[i];
        var id = "tilde-mermaid-" + seq + "-" + i;
        var res = await mermaid.render(id, el.dataset.mermaidSrc);
        if (seq === renderSeq) {
          el.innerHTML = res.svg;
        }
      }
    }

    await renderAll();

    var lastDark = isDarkTheme();
    var observer = new MutationObserver(function () {
      var nowDark = isDarkTheme();
      if (nowDark !== lastDark) {
        lastDark = nowDark;
        renderAll();
      }
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initMermaid);
  } else {
    initMermaid();
  }
})();

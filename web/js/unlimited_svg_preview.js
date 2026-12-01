// Frontend for the Unlimited-SVG nodes:
//  - live preview: the generating nodes send the drawing so far as valid SVG ("unlimited_svg.preview") as each
//    element is drawn; it is shown on the node, so a bad generation can be cancelled early and retried.
//  - part list: Refine Region returns its SVG's groups as UI output ("usvg_parts"); they are listed on the node and
//    clicking one selects it for `redo part` (sets the `part` and `method` widgets).
const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

function findNode(executionId) {
  // ids of nodes inside subgraphs are paths like "12:5"
  let graph = app.rootGraph ?? app.graph;
  let node = null;
  for (const part of String(executionId).split(":")) {
    node = graph?.getNodeById(Number(part));
    if (!node) return null;
    graph = node.subgraph;
  }
  return node;
}

function domWidget(node, name, minHeight, create) {
  let widget = node.widgets?.find((w) => w.name === name);
  if (!widget) {
    const element = create();
    widget = node.addDOMWidget(name, name, element, { serialize: false, hideOnZoom: false, getMinHeight: () => minHeight });
    widget.element = element;
    node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
  }
  return widget.element;
}

// ---- live preview -------------------------------------------------------------------------------------------

function previewImage(node) {
  return domWidget(node, "svg_live_preview", 256, () => {
    const img = document.createElement("img");
    Object.assign(img.style, { width: "100%", height: "100%", objectFit: "contain" });
    return img;
  });
}

// ---- part list ----------------------------------------------------------------------------------------------

const LIST_STYLE = `
.usvg-parts { display: flex; flex-direction: column; width: 100%; height: 100%; font: 12px sans-serif;
  color: var(--input-text, #ddd); }
.usvg-parts-caption { padding: 2px 4px; min-height: 16px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; opacity: 0.8; }
.usvg-parts-list { flex: 1; min-height: 0; overflow-y: auto; background: var(--comfy-input-bg, #222); border-radius: 4px; }
.usvg-parts-row { padding: 2px 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; }
.usvg-parts-row:hover { background: rgba(255, 255, 255, 0.08); }
.usvg-parts-row.selected { background: #2f6fbd; color: #fff; }
.usvg-parts-index { display: inline-block; min-width: 2.5em; opacity: 0.6; }
`;

function ensureStyle() {
  if (document.getElementById("usvg-parts-style")) return;
  const style = document.createElement("style");
  style.id = "usvg-parts-style";
  style.textContent = LIST_STYLE;
  document.head.appendChild(style);
}

function showPartList(node, parts) {
  ensureStyle();
  const root = domWidget(node, "svg_part_list", 200, () => {
    const box = document.createElement("div");
    box.className = "usvg-parts";
    box.innerHTML = '<div class="usvg-parts-caption"></div><div class="usvg-parts-list"></div>';
    return box;
  });
  const caption = root.querySelector(".usvg-parts-caption");
  const list = root.querySelector(".usvg-parts-list");
  const partWidget = node.widgets?.find((w) => w.name === "part");
  const methodWidget = node.widgets?.find((w) => w.name === "method");
  const rows = [{ index: 0, depth: 0, label: "(none: use the painted region)" }, ...parts];

  const render = () => {
    const selected = partWidget?.value ?? 0;
    const chosen = rows.find((r) => r.index === selected);
    caption.textContent = selected && chosen ? `Selected #${chosen.index} ${chosen.label}. Queue to redo it.` : "Click a part to redo it, then queue again.";
    for (const el of list.children) el.classList.toggle("selected", Number(el.dataset.index) === selected);
  };

  list.replaceChildren(
    ...rows.map((row) => {
      const el = document.createElement("div");
      el.className = "usvg-parts-row";
      el.dataset.index = row.index;
      el.style.paddingLeft = `${6 + row.depth * 14}px`;
      const index = document.createElement("span");
      index.className = "usvg-parts-index";
      index.textContent = row.index ? row.index : "";
      el.append(index, row.label);
      el.onclick = () => {
        if (!partWidget) return;
        partWidget.value = row.index;
        partWidget.callback?.(row.index);
        if (row.index && methodWidget && methodWidget.value !== "redo part") {
          methodWidget.value = "redo part";
          methodWidget.callback?.(methodWidget.value);
        }
        render();
        node.setDirtyCanvas?.(true, true);
      };
      return el;
    }),
  );
  render();
}

app.registerExtension({
  name: "UnlimitedSVG.Frontend",
  setup() {
    api.addEventListener("unlimited_svg.preview", ({ detail }) => {
      const node = findNode(detail.node);
      if (!node) return;
      previewImage(node).src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(detail.svg);
      node.setDirtyCanvas?.(true, true);
    });
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "UnlimitedSVG_RefineRegion") return;
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      if (message?.usvg_parts) showPartList(this, message.usvg_parts);
    };
  },
});

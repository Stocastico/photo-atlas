import { italian, tr } from "./language.js";
// Duplicates / bursts view.
import { api } from "./api.js";
import { openPhotoById } from "./lightbox.js";
import { $, esc, toast } from "./util.js";

// ---- duplicates / bursts --------------------------------------------------
// The "remove set" for a group is every shot whose checkbox is ticked — the
// cover (best of N) starts unticked, the rest unticked, but the user can override.
function dupSelectedIds(section) {
  return [...section.querySelectorAll("input[type=checkbox]:checked")]
    .map((c) => Number(c.dataset.id));
}

function compare(group) {
  const dialog = document.createElement("dialog");
  dialog.className = "comparison";
  dialog.setAttribute("aria-label", tr("Compare"));
  const close = document.createElement("button");
  close.className = "ghost";
  close.textContent = tr("Close");
  close.onclick = () => dialog.close();
  dialog.append(close);
  const panels = document.createElement("div");
  for (const index of [0, 1]) {
    const panel = document.createElement("section");
    const select = document.createElement("select");
    select.setAttribute("aria-label", tr("Compare") + " " + (index + 1));
    group.photos.forEach((photo, i) => {
      select.add(new Option((i + 1) + ". " + photo.filename, String(i)));
    });
    const img = document.createElement("img");
    const caption = document.createElement("p");
    select.onchange = () => {
      const photo = group.photos[select.selectedIndex];
      img.src = "/api/preview/" + photo.id;
      img.alt = photo.filename;
      caption.textContent = [photo.favorite ? "★" : "", photo.taken_at,
        photo.width && photo.height ? photo.width + " × " + photo.height : ""].filter(Boolean).join(" · ");
    };
    select.selectedIndex = index;
    select.onchange();
    panel.append(select, img, caption);
    panels.append(panel);
  }
  dialog.append(panels);
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
}

async function dupAction(section, action) {
  const ids = dupSelectedIds(section);
  if (!ids.length) { toast(tr("Nothing selected to remove.")); return; }
  if (action === "delete") {
    const ok = window.confirm(italian
      ? `Spostare ${ids.length} originali nel cestino di Photo Atlas? Le schede e i nomi associati saranno rimossi dal catalogo.`
      :
      `Delete ${ids.length} file${ids.length === 1 ? "" : "s"} from the library? `
      + "Originals are moved to the Photo Atlas trash (empty it with `photo-atlas empty-trash`).");
    if (!ok) return;
    const result = await api("/api/photos/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
    });
    toast(`Moved ${result.files} file${result.files === 1 ? "" : "s"} to trash.`
      + (result.failed ? ` ${result.failed} could not be moved and stayed in the library.` : ""));
  } else {
    await api("/api/photos/bulk", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids, action: "hide" }),
    });
    toast(`Hid ${ids.length} shot${ids.length === 1 ? "" : "s"}.`);
  }
  renderDuplicates(); // groups shift once members are removed/hidden
}

let currentPage;
export async function renderDuplicates(offset = 0) {
  const wrap = $("#duplicates");
  if (!wrap) return;
  currentPage?.abort();
  const request = new AbortController();
  currentPage = request;
  let data;
  try {
    data = await api(`/api/duplicates?limit=20&offset=${offset}`, { signal: request.signal });
  } catch (_) { return; }
  if (request !== currentPage) return;
  if (!offset) wrap.replaceChildren();
  const groups = data.groups;
  const count = data.count ?? groups.length;
  $("#duplicates-empty").style.display = count ? "none" : "block";
  const summary = $("#dup-summary");
  if (summary) {
    summary.textContent = italian ? `${count} gruppi · ${count + data.redundant} foto`
      : `${count} sets · ${count + data.redundant} photos`;
  }
  wrap.querySelector(".more-duplicates")?.remove();

  for (const g of groups) {
    const sec = document.createElement("section");
    sec.className = "dup-group";
    const head = document.createElement("div");
    head.className = "trip-head";
    const h = document.createElement("h3");
    h.textContent = italian ? `${g.count} scatti simili` : `${g.count} similar shots`;
    head.appendChild(h);
    const meta = document.createElement("span");
    meta.className = "trip-meta";
    meta.textContent = "★ " + tr("Suggested cover");
    head.appendChild(meta);
    const compareBtn = document.createElement("button");
    compareBtn.type = "button";
    compareBtn.className = "ghost";
    compareBtn.textContent = tr("Compare");
    compareBtn.onclick = () => compare(g);
    head.appendChild(compareBtn);
    const hideBtn = document.createElement("button");
    hideBtn.className = "ghost";
    hideBtn.type = "button";
    hideBtn.textContent = tr("🙈 Hide selected");
    hideBtn.onclick = () => dupAction(sec, "hide");
    const delBtn = document.createElement("button");
    delBtn.className = "ghost danger";
    delBtn.type = "button";
    delBtn.textContent = tr("🗑 Delete selected");
    delBtn.onclick = () => dupAction(sec, "delete");
    head.appendChild(hideBtn);
    head.appendChild(delBtn);
    sec.appendChild(head);

    const strip = document.createElement("div");
    strip.className = "memory-strip";
    for (const p of g.photos) {
      const isCover = p.id === g.cover_id;
      const card = document.createElement("label");
      card.className = "dup-card" + (isCover ? " cover" : "");
      card.innerHTML = `
        <input type="checkbox" data-id="${p.id}"
          aria-label="Mark ${esc(p.filename)} for removal" />
        ${isCover ? '<span class="dup-best" title="Suggested cover">★</span>' : ""}
        <img loading="lazy" decoding="async" src="/api/thumb/${p.id}" alt="${esc(p.filename)}" />`;
      // Clicking the thumbnail opens the lightbox; the checkbox handles selection.
      card.querySelector("img").onclick = (e) => { e.preventDefault(); openPhotoById(p.id); };
      strip.appendChild(card);
    }
    sec.appendChild(strip);
    wrap.appendChild(sec);
  }
  const next = offset + groups.length;
  if (groups.length && next < count) {
    const more = document.createElement("button");
    more.className = "ghost more-duplicates";
    more.textContent = italian ? "Altri gruppi" : "More groups";
    more.onclick = () => renderDuplicates(next);
    wrap.appendChild(more);
  }
}

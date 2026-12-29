// Only static UI strings are translated. Never translate user names or filenames.
import { pref, setPref } from "./state.js";

export const italian = pref("language", globalThis.navigator?.language?.split("-")[0]) === "it";
const labels = {
  "Skip to content": "Vai ai contenuti", Views: "Viste", Filters: "Filtri",
  Photos: "Foto", Memories: "Ricordi", Trips: "Viaggi", Duplicates: "Duplicati",
  Map: "Mappa", People: "Persone", "Name faces": "Identifica volti", "✨ Smart": "✨ IA",
  "Search photos by name, place or camera": "Cerca per nome, luogo o fotocamera",
  "Search name, place, camera…": "Nome, luogo, fotocamera…",
  "Describe a photo… (e.g. kids on the beach)": "Descrivi una foto, ad esempio bambini al mare",
  Group: "Raggruppa", Size: "Dimensioni", "Thumbnail size": "Dimensione miniature",
  "By month": "Per mese", "By year": "Per anno", "By day": "Per giorno",
  "By folder": "Per cartella", "No grouping": "Nessuno", Sort: "Ordina",
  "Newest first": "Più recenti", "Oldest first": "Più vecchie",
  "Filename (A–Z)": "Nome (A–Z)", "Filename (Z–A)": "Nome (Z–A)",
  "Recently indexed": "Ultime aggiunte", "Bulk actions": "Azioni multiple",
  "★ Favorite": "★ Aggiungi ai preferiti", "☆ Unfavorite": "☆ Togli dai preferiti",
  "🙈 Hide": "🙈 Nascondi", Unhide: "Mostra", "⬇ Export…": "⬇ Esporta…",
  "Select all": "Seleziona tutto", Clear: "Deseleziona", "Clear all": "Azzera filtri",
  "Quick filters": "Filtri rapidi", "★ Favorites": "★ Preferiti", "👤 Has people": "👤 Con persone",
  "🙈 Hidden": "🙈 Nascoste", "Type of picture": "Tipo di foto", "Known people": "Persone note",
  Country: "Paese", City: "Città", Place: "Luogo", Year: "Anno", Camera: "Fotocamera",
  "Smart albums": "Album dinamici", "💾 Save current search": "💾 Salva ricerca",
  "Date taken": "Data dello scatto", "No photos match these filters.": "Nessuna foto con questi filtri.",
  "Loading…": "Caricamento…", "Could not load photos.": "Impossibile caricare le foto.",
  "Your library is empty": "La raccolta è vuota", "On this day": "Oggi negli anni passati",
  "Duplicates & bursts": "Duplicati e raffiche", "Load OpenStreetMap tiles online": "Carica la mappa online da OpenStreetMap",
  "No geotagged photos match these filters.": "Nessuna foto geolocalizzata con questi filtri.",
  "No one named yet. Use “Name faces”.": "Nessun nome assegnato. Usa “Identifica volti”.",
  "⚡ Quick review": "⚡ Revisione rapida", "✨ Auto-tag faces from my names": "✨ Riconosci i volti",
  "Review guesses": "Controlla i suggerimenti", "Photo detail": "Dettagli foto", Close: "Chiudi",
  "Previous photo": "Foto precedente", "Next photo": "Foto successiva", "Keyboard shortcuts": "Scorciatoie",
  "Play slideshow": "Avvia presentazione", "Always show face boxes": "Mostra sempre i volti",
  "Add to favorites": "Aggiungi ai preferiti", "Remove from favorites": "Rimuovi dai preferiti",
  "Toggle favorite": "Modifica preferito", "🙈 Hide selected": "🙈 Nascondi selezione",
  "🗑 Delete selected": "🗑 Elimina selezione", "Compare": "Confronta", "Suggested cover": "Copertina suggerita",
  "Nothing selected to remove.": "Seleziona prima le foto da rimuovere.",
};
export function tr(value) {
  return italian && Object.hasOwn(labels, value) ? labels[value] : value;
}

export function setupLanguage() {
  const button = document.querySelector("#language");
  if (!button) return;
  button.textContent = italian ? "EN" : "IT";
  button.onclick = () => {
    setPref("language", italian ? "en" : "it");
    location.reload();
  };
  if (!italian) return;
  document.documentElement.lang = "it";
  for (const el of document.querySelectorAll("body *:not(script):not(code)")) {
    for (const attr of ["aria-label", "title", "placeholder"]) {
      if (el.hasAttribute(attr)) el.setAttribute(attr, tr(el.getAttribute(attr)));
    }
    for (const node of el.childNodes) {
      if (node.nodeType !== Node.TEXT_NODE) continue;
      const key = node.nodeValue.trim();
      if (tr(key) !== key) node.nodeValue = node.nodeValue.replace(key, tr(key));
    }
  }
  document.querySelector("#view-duplicates .tagline").textContent =
    "Confronta gli scatti prima di selezionarli. La stella suggerisce una copertina. Nascondere è reversibile. Elimina sposta gli originali nel cestino e cancella le schede dal catalogo.";
}
